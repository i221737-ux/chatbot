"""WhatsApp Cloud API connector.

Meta sends each incoming WhatsApp message to POST /whatsapp/webhook; the bot replies
through the Graph API. Each customer's phone number gets its own cart/session.

Required environment variables (see WHATSAPP_SETUP.md):
  WHATSAPP_TOKEN            access token from your Meta app
  WHATSAPP_PHONE_NUMBER_ID  the "Phone number ID" (not the phone number itself)
  WHATSAPP_VERIFY_TOKEN     any secret string you choose; type the same one in Meta's webhook form
  WHATSAPP_APP_SECRET       (recommended) app secret, used to check requests really come from Meta
  WHATSAPP_API_VERSION      optional, default v21.0
"""
import hashlib
import hmac
import json
import os
import re
import threading
import urllib.request
from collections import OrderedDict

from flask import Blueprint, abort, request

bp = Blueprint("whatsapp", __name__)
_bot = None
_sessions = {}
_seen = OrderedDict()          # message ids already handled (Meta retries deliveries)
_lock = threading.Lock()


def init(bot, session_cls):
    global _bot, _Session
    _bot, _Session = bot, session_cls


def env(name, default=None):
    return os.environ.get(name, default)


def to_whatsapp_format(text: str) -> str:
    """Our replies use **bold** / *italic*; WhatsApp uses *bold* / _italic_."""
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"_\1_", text)   # *x* -> _x_
    return text.replace("**", "*")


def send_text(to: str, body: str):
    token, phone_id = env("WHATSAPP_TOKEN"), env("WHATSAPP_PHONE_NUMBER_ID")
    if not token or not phone_id:
        print(f"[whatsapp] not configured; would send to {to}: {body[:80]!r}")
        return
    url = f"https://graph.facebook.com/{env('WHATSAPP_API_VERSION', 'v21.0')}/{phone_id}/messages"
    payload = {"messaging_product": "whatsapp", "to": to, "type": "text",
               "text": {"preview_url": False, "body": body[:4096]}}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            r.read()
    except urllib.error.HTTPError as e:
        print(f"[whatsapp] send failed {e.code}: {e.read().decode(errors='replace')[:300]}")
    except Exception as e:  # network errors shouldn't crash the server
        print(f"[whatsapp] send failed: {e}")


def handle_message(sender: str, text: str):
    with _lock:
        s = _sessions.get(sender)
        if s is None:
            s = _sessions[sender] = _Session()
            s.id = f"wa-{sender[-4:]}"   # staff screen shows last 4 digits only
        reply = _bot.respond(s, text)
    send_text(sender, to_whatsapp_format(reply))


@bp.get("/whatsapp/webhook")
def verify():
    """Meta calls this once when you save the webhook URL."""
    if (request.args.get("hub.mode") == "subscribe"
            and env("WHATSAPP_VERIFY_TOKEN")
            and hmac.compare_digest(request.args.get("hub.verify_token", ""), env("WHATSAPP_VERIFY_TOKEN"))):
        return request.args.get("hub.challenge", ""), 200
    abort(403)


@bp.post("/whatsapp/webhook")
def incoming():
    secret = env("WHATSAPP_APP_SECRET")
    if secret:
        expected = "sha256=" + hmac.new(secret.encode(), request.get_data(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, request.headers.get("X-Hub-Signature-256", "")):
            abort(403)
    data = request.get_json(silent=True) or {}
    for entry in data.get("entry", []):
        for change in entry.get("changes", []):
            for msg in change.get("value", {}).get("messages", []):
                mid = msg.get("id")
                with _lock:
                    if mid in _seen:
                        continue
                    _seen[mid] = True
                    if len(_seen) > 5000:
                        _seen.popitem(last=False)
                sender = msg.get("from")
                if msg.get("type") == "text":
                    text = msg["text"]["body"]
                elif msg.get("type") == "interactive":
                    inter = msg["interactive"]
                    text = (inter.get("button_reply") or inter.get("list_reply") or {}).get("title", "")
                else:
                    text = None
                if text is None:  # voice notes, images, stickers...
                    threading.Thread(target=send_text, args=(sender,
                        "Sorry, I can only read text messages. Please type your order. 🙏\n"
                        "معذرت، میں صرف تحریری پیغامات پڑھ سکتا ہوں۔"), daemon=True).start()
                    continue
                # reply in the background so Meta gets its 200 OK immediately
                threading.Thread(target=handle_message, args=(sender, text), daemon=True).start()
    return "ok", 200
