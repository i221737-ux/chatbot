"""Dialogue manager: cart, bill calculation, order placement, staff handoff.

All prices and dish facts come from data/menu.json -- the bot never invents them.
Replies are given in the customer's language: English, Urdu script or Roman Urdu.
"""
import json
import threading
import uuid
from datetime import datetime
from pathlib import Path

import os

from i18n import CATEGORY_NAMES, t
from nlu import EntityExtractor, detect_language, load_menu, tokenize

# PyTorch on your laptop (GPU); plain NumPy on servers, where torch isn't installed.
try:
    if os.environ.get("BOT_BACKEND") == "numpy":
        raise ImportError
    import torch
    from model import IntentTransformer
    from model_vocab import Vocab
except ImportError:
    torch = None

ROOT = Path(__file__).parent
ORDERS_FILE = ROOT / "data" / "orders.json"
CONFIDENCE_THRESHOLD = 0.70
YES_WORDS = {"yes", "yeah", "ok", "okay", "sure", "confirm", "haan", "han", "ji", "jee", "ہاں", "جی"}
_lock = threading.Lock()


def IntentClassifier():
    if torch is None:
        from model_numpy import NumpyIntentModel
        m = NumpyIntentModel(ROOT / "models" / "intent_model.npz")
        m.device = "cpu (numpy)"
        return m
    return TorchIntentClassifier()


class TorchIntentClassifier:
    def __init__(self, path=ROOT / "models" / "intent_model.pt"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(path, map_location=self.device)
        self.labels = ckpt["labels"]
        self.vocab = Vocab([])
        self.vocab.itos = ckpt["vocab"]
        self.vocab.stoi = {w: i for i, w in enumerate(self.vocab.itos)}
        self.model = IntentTransformer(len(self.vocab), len(self.labels)).to(self.device)
        self.model.load_state_dict(ckpt["state"])
        self.model.eval()

    def predict(self, tokens):
        with torch.no_grad():
            return self._predict(tokens)

    def _predict(self, tokens):
        ids = torch.tensor([self.vocab.encode(tokens)], device=self.device)
        ng = torch.tensor([self.vocab.encode_ngrams(tokens)], device=self.device)
        probs = self.model(ids, ng).softmax(-1)[0]
        conf, idx = probs.max(0)
        return self.labels[idx.item()], conf.item()


# ---------- order storage (shared with the staff/kitchen screen) ----------
def load_orders():
    if ORDERS_FILE.exists():
        return json.loads(ORDERS_FILE.read_text(encoding="utf-8"))
    return []


def save_orders(orders):
    ORDERS_FILE.write_text(json.dumps(orders, indent=2, ensure_ascii=False), encoding="utf-8")


def add_record(record):
    with _lock:
        orders = load_orders()
        orders.append(record)
        save_orders(orders)


class RestaurantBot:
    """One shared bot (model + menu); per-customer state lives in Session."""

    def __init__(self):
        self.menu = load_menu()
        self.cfg = self.menu["restaurant"]
        self.items = {it["id"]: it for it in self.menu["items"]}
        self.extractor = EntityExtractor(self.menu)
        self.classifier = IntentClassifier()

    # ---------- formatting helpers ----------
    def money(self, x, lang="en"):
        if lang == "ur":
            return f"{x:,.0f} {self.cfg.get('currency_ur', self.cfg['currency'])}"
        return f"{self.cfg['currency']} {x:,.0f}"

    def name(self, it, lang):
        return it.get("name_ur", it["name"]) if lang == "ur" else it["name"]

    def cfg_text(self, key, lang):
        return self.cfg.get(f"{key}_{lang}", self.cfg[key])

    def bill(self, cart):
        lines = [(self.items[i], q) for i, q in cart.items()]
        subtotal = sum(it["price"] * q for it, q in lines)
        discount = subtotal * self.cfg["discount_rate"] if subtotal >= self.cfg["discount_threshold"] else 0
        tax = (subtotal - discount) * self.cfg["tax_rate"]
        total = subtotal - discount + tax
        return {
            "lines": [{"id": it["id"], "name": it["name"], "name_ur": it.get("name_ur", it["name"]), "qty": q,
                       "price": it["price"], "amount": it["price"] * q} for it, q in lines],
            "subtotal": subtotal, "discount": round(discount, 2), "tax": round(tax, 2), "total": round(total, 2),
        }

    def bill_text(self, cart, lang):
        b, m = self.bill(cart), (lambda x: self.money(x, lang))
        rows = [f"{l['qty']} × {self.name(self.items[l['id']], lang)} — {m(l['amount'])}" for l in b["lines"]]
        rows.append(f"{t('subtotal', lang)}: {m(b['subtotal'])}")
        if b["discount"]:
            label = t("discount", lang, pct=int(self.cfg["discount_rate"] * 100), thr=m(self.cfg["discount_threshold"]))
            rows.append(f"{label}: −{m(b['discount'])}")
        rows.append(f"{t('tax', lang, pct=int(self.cfg['tax_rate'] * 100))}: {m(b['tax'])}")
        rows.append(f"**{t('total', lang)}: {m(b['total'])}**")
        return "\n".join(rows)

    def category_text(self, cat, lang):
        title = CATEGORY_NAMES.get(cat, {}).get(lang, cat.title())
        its = [it for it in self.menu["items"] if it["category"] == cat]
        return f"**{title}**\n" + "\n".join(f"• {self.name(it, lang)} — {self.money(it['price'], lang)}" for it in its)

    # ---------- main entry ----------
    def respond(self, session, text):
        text = (text or "").strip()
        session.lang = detect_language(text, session.lang)
        L = session.lang
        if not text:
            return t("empty_msg", L)
        ext = self.extractor.extract(text)
        intent, conf = self.classifier.predict(ext["tokens"])
        session.log.append({"user": text, "intent": intent, "conf": round(conf, 3), "lang": L})

        # Context: a yes/no after "confirm your order?"
        if session.pending == "confirm" and intent not in ("affirm", "deny") and not ext["items"]:
            if set(tokenize(text)) & YES_WORDS:
                intent = "affirm"
        if conf < CONFIDENCE_THRESHOLD or intent == "out_of_scope":
            if ext["items"]:
                intent = "order_item"   # a bare dish name is almost always an order
            else:
                session.misses += 1
                if session.misses >= 2:
                    return self._handoff(session, text, "bot could not understand")
                return t("fallback", L)
        session.misses = 0
        handler = getattr(self, f"_h_{intent}", None)
        reply = handler(session, ext) if handler else t("cant_help", L)
        if intent != "confirm_order" and (session.pending != "confirm" or intent in ("affirm", "deny")):
            session.pending = None
        return reply

    # ---------- intent handlers ----------
    def _h_greet(self, s, e):
        return t("greet", s.lang, name=self.cfg["name"])

    def _h_goodbye(self, s, e):
        extra = t("goodbye_cart", s.lang) if s.cart else ""
        return t("goodbye", s.lang, name=self.cfg["name"], extra=extra)

    def _h_thanks(self, s, e):
        return t("thanks", s.lang)

    def _h_show_menu(self, s, e):
        cats = e["categories"] or list(self.menu["categories"])
        return "\n\n".join(self.category_text(c, s.lang) for c in dict.fromkeys(cats)) + "\n\n" + t("menu_tail", s.lang)

    def _h_order_item(self, s, e):
        L = s.lang
        if not e["items"]:
            if e["categories"]:
                return t("which_one", L) + "\n\n" + self.category_text(e["categories"][0], L)
            return t("what_order", L)
        added = []
        for x in e["items"]:
            q = x["qty"] or 1
            if q > 50:
                return t("bulk", L, q=q)
            s.cart[x["id"]] = s.cart.get(x["id"], 0) + q
            it = self.items[x["id"]]
            added.append(f"{q} × {self.name(it, L)} ({self.money(it['price'] * q, L)})")
        reply = t("added", L, items=t("and", L).join(added), sub=self.money(self.bill(s.cart)["subtotal"], L))
        cats_in_cart = {self.items[i]["category"] for i in s.cart}
        if "drinks" not in cats_in_cart and not any(i.startswith("deal") for i in s.cart):
            reply += t("upsell", L)
        return reply + t("added_tail", L)

    def _h_remove_item(self, s, e):
        L = s.lang
        if not e["items"]:
            return t("which_remove", L) + (self.bill_text(s.cart, L) if s.cart else t("empty_paren", L))
        msgs = []
        for x in e["items"]:
            name = self.name(self.items[x["id"]], L)
            if x["id"] not in s.cart:
                msgs.append(t("not_in_cart", L, name=name))
                continue
            q = min(x["qty"] or s.cart[x["id"]], s.cart[x["id"]])
            s.cart[x["id"]] -= q
            if s.cart[x["id"]] <= 0:
                del s.cart[x["id"]]
            msgs.append(t("removed", L, q=q, name=name))
        tail = f"\n\n{self.bill_text(s.cart, L)}" if s.cart else t("now_empty", L)
        return " ".join(msgs) + tail

    def _h_view_cart(self, s, e):
        if not s.cart:
            return t("cart_empty", s.lang)
        return t("cart_header", s.lang) + self.bill_text(s.cart, s.lang)

    def _h_get_bill(self, s, e):
        if not s.cart:
            return t("bill_empty", s.lang, zero=self.money(0, s.lang))
        return t("bill_header", s.lang) + self.bill_text(s.cart, s.lang) + t("bill_footer", s.lang)

    def _h_confirm_order(self, s, e):
        if not s.cart:
            return t("confirm_empty", s.lang)
        s.pending = "confirm"
        return t("confirm_ask", s.lang, bill=self.bill_text(s.cart, s.lang))

    def _h_affirm(self, s, e):
        if s.pending != "confirm":
            return t("affirm_idle", s.lang)
        s.pending = None
        b = self.bill(s.cart)
        order_id = f"SG-{uuid.uuid4().hex[:5].upper()}"
        add_record({"type": "order", "id": order_id, "session": s.id, "status": "new", "lang": s.lang,
                    "time": datetime.now().isoformat(timespec="seconds"), **b})
        s.cart.clear()
        return t("placed", s.lang, oid=order_id, total=self.money(b["total"], s.lang), mins=self.cfg["prep_minutes"])

    def _h_deny(self, s, e):
        if s.pending == "confirm":
            s.pending = None
            return t("deny_pending", s.lang)
        return t("deny_idle", s.lang)

    def _h_cancel_order(self, s, e):
        if not s.cart:
            return t("cancel_empty", s.lang)
        s.cart.clear()
        s.pending = None
        return t("cancelled", s.lang)

    def _h_item_info(self, s, e):
        L = s.lang
        if e["items"]:
            out = []
            for x in e["items"]:
                it = self.items[x["id"]]
                line = f"**{self.name(it, L)}** — {self.money(it['price'], L)}\n{it.get('desc_' + L, it['desc'])}"
                if x["qty"] and x["qty"] > 1:
                    line += t("n_cost", L, q=x["qty"], amt=self.money(it["price"] * x["qty"], L))
                out.append(line)
            return "\n\n".join(out)
        if e["categories"]:
            return self.category_text(e["categories"][0], L)
        return t("which_dish", L)

    def _h_recommend(self, s, e):
        L = s.lang
        pool = [it for it in self.menu["items"] if it.get("popular")]
        if e["categories"]:
            pool = [it for it in self.menu["items"] if it["category"] == e["categories"][0]] or pool
            pool = sorted(pool, key=lambda it: not it.get("popular"))[:3]
        return t("recommend", L) + "\n".join(
            f"• **{self.name(it, L)}** — {self.money(it['price'], L)}: {it.get('desc_' + L, it['desc'])}" for it in pool)

    def _h_hours(self, s, e):
        return self.cfg_text("hours", s.lang)

    def _h_location(self, s, e):
        return self.cfg_text("location", s.lang)

    def _h_payment(self, s, e):
        return self.cfg_text("payment", s.lang)

    def _h_talk_to_human(self, s, e):
        return self._handoff(s, s.log[-1]["user"], "customer asked for staff")

    def _h_complaint(self, s, e):
        return t("sorry", s.lang) + self._handoff(s, s.log[-1]["user"], "complaint")

    def _handoff(self, s, message, reason):
        s.misses = 0
        add_record({"type": "help", "id": f"HELP-{uuid.uuid4().hex[:4].upper()}", "session": s.id,
                    "status": "new", "time": datetime.now().isoformat(timespec="seconds"),
                    "reason": reason, "message": message})
        return t("handoff", s.lang)


class Session:
    def __init__(self):
        self.id = uuid.uuid4().hex[:8]
        self.cart: dict[str, int] = {}
        self.pending = None
        self.misses = 0
        self.lang = "en"
        self.log = []
