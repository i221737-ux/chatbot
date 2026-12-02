"""Entity extraction: finds menu items, categories and quantities in user text.

Items are replaced by <item>, categories by <cat>, numbers by <num> so the
intent model learns sentence *structure*, not specific dish names. This means
you can add new dishes to menu.json without retraining.
"""
import difflib
import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

NUM_WORDS = {
    # English
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "a": 1, "an": 1, "single": 1, "couple": 2, "dozen": 12,
    # Roman Urdu
    "ek": 1, "aik": 1, "ik": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "panch": 5,
    "paanch": 5, "chhe": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10, "barah": 12,
    # Urdu script
    "ایک": 1, "دو": 2, "تین": 3, "چار": 4, "پانچ": 5, "چھ": 6, "سات": 7, "آٹھ": 8,
    "نو": 9, "دس": 10, "بارہ": 12,
}
# Soft numbers count as quantity only when directly before an item; they are
# never turned into <num> tokens because they appear in normal sentences
# ("a", or "do" as in "do you have ...").
SOFT_NUMS = {"a", "an", "single", "couple", "do", "ek", "ik"}

# Latin words, digits, or Urdu-script words (letters U+0621..U+06D3 and Urdu digits;
# excludes Urdu punctuation like ، ؟ ۔)
TOKEN_RE = re.compile(r"<\w+>|[a-z0-9']+|[ء-غف-ي٠-٩ٹ-ۓ۰-۹]+")
# unify Arabic/Urdu letter variants and drop diacritics so spellings match
_URDU_NORMALIZE = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ۃ": "ہ", "‌": None, "‍": None, "ـ": None})
_DIACRITICS = re.compile(r"[ً-ٰٟ]")


def normalize(text: str) -> str:
    return _DIACRITICS.sub("", text.lower().translate(_URDU_NORMALIZE))


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize(text))


URDU_SCRIPT = re.compile(r"[؀-ۿ]")
ROMAN_URDU_WORDS = {
    "mujhe", "mujhy", "mjhe", "chahiye", "chahye", "chaiye", "chahiay", "kya", "hai", "hain", "hay", "kitna",
    "kitne", "kitni", "dein", "karo", "karein", "kar", "bhai", "yaar", "mera", "meri", "mere", "aap", "ap",
    "nahi", "nahin", "nai", "haan", "han", "ji", "jee", "acha", "theek", "thik", "shukriya", "khuda", "hafiz",
    "salam", "aur", "bhi", "batao", "bataen", "dikhao", "dikha", "hatao", "hata", "khana", "kahan", "kab",
    "kaun", "kon", "sab", "liye", "wala", "wali", "ka", "ki", "ke", "mein", "hoga", "hua", "hue", "bana",
    "bilkul", "zaroor", "lagao", "laga", "bhej", "bhejo", "dena", "de", "milta", "milega", "abhi", "bas",
}
ENGLISH_WORDS = {
    "i", "want", "the", "please", "show", "what", "my", "is", "can", "you", "would", "like", "give", "me",
    "how", "much", "yes", "no", "thanks", "thank", "add", "remove", "order", "and", "have", "get", "hello",
    "hi", "bill", "confirm", "where", "when", "are", "of", "with", "to", "some",
}


def detect_language(text: str, previous: str = "en") -> str:
    """'ur' = Urdu script, 'roman' = Roman Urdu, 'en' = English. Ambiguous text keeps the previous language."""
    if URDU_SCRIPT.search(text):
        return "ur"
    toks = set(tokenize(text))
    roman, eng = len(toks & ROMAN_URDU_WORDS), len(toks & ENGLISH_WORDS)
    # Roman Urdu sentences borrow many English words ("order confirm kar do"), so Urdu
    # markers win ties, and any marker keeps an ongoing Roman Urdu conversation in Roman Urdu.
    if roman and (roman >= eng or previous == "roman"):
        return "roman"
    if eng > roman:
        return "en"
    return previous


def load_menu(path: Path = DATA_DIR / "menu.json") -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class EntityExtractor:
    def __init__(self, menu: dict):
        self.items = {it["id"]: it for it in menu["items"]}
        self.alias_to_item: dict[str, str] = {}
        for it in menu["items"]:
            for a in it["aliases"] + [it["name"].lower()]:
                self.alias_to_item[" ".join(tokenize(a))] = it["id"]
        self.alias_to_cat: dict[str, str] = {}
        for cat, aliases in menu["categories"].items():
            for a in aliases + [cat]:
                self.alias_to_cat[" ".join(tokenize(a))] = cat
        self.max_n = max(len(a.split()) for a in list(self.alias_to_item) + list(self.alias_to_cat))

    def _lookup(self, phrase: str, table: dict, fuzzy: bool):
        if phrase in table:
            return table[phrase]
        singular = " ".join(w[:-1] if w.endswith("s") and len(w) > 3 else w for w in phrase.split())
        if singular in table:
            return table[singular]
        # tolerate typos like "biryanni", "zingr" -- but never fuzzy-match phrases containing number
        # words, so "daal do" (put in) can't turn into "deal do" (Deal 2)
        if fuzzy and len(phrase) >= 4 and not any(w in NUM_WORDS for w in phrase.split()):
            m = difflib.get_close_matches(phrase, table.keys(), n=1, cutoff=0.84)
            if m and len(m[0].split()) == len(phrase.split()):
                return table[m[0]]
        return None

    def extract(self, text: str) -> dict:
        toks = tokenize(text)
        n_tok = len(toks)
        labels: list[str | None] = [None] * n_tok   # replacement token per position
        spans = []  # (start, end, kind, value)

        # 1) items, then categories; longest phrase first
        for kind, table in (("item", self.alias_to_item), ("cat", self.alias_to_cat)):
            for n in range(self.max_n, 0, -1):
                for i in range(n_tok - n + 1):
                    if any(labels[j] for j in range(i, i + n)):
                        continue
                    phrase = " ".join(toks[i:i + n])
                    val = self._lookup(phrase, table, fuzzy=(kind == "item"))
                    if val:
                        spans.append((i, i + n, kind, val))
                        for j in range(i, i + n):
                            labels[j] = f"<{kind}>"

        # 2) numbers
        nums = {}
        for i, t in enumerate(toks):
            if labels[i]:
                continue
            if t.isdigit():
                nums[i] = int(t)
                labels[i] = "<num>"
            elif t in NUM_WORDS:
                nums[i] = NUM_WORDS[t]
                if t not in SOFT_NUMS:
                    labels[i] = "<num>"

        # 3) quantity for each item = number just before it (e.g. "2 zinger")
        items, cats = [], []
        for start, end, kind, val in sorted(spans):
            if kind == "item":
                qty = None
                for k in (start - 1, start - 2):
                    if k >= 0 and k in nums:
                        qty = nums[k]
                        break
                items.append({"id": val, "qty": qty})
            else:
                cats.append(val)

        # normalized token sequence for the classifier (collapse multi-token spans)
        norm, prev = [], None
        for i, t in enumerate(toks):
            lab = labels[i]
            if lab in ("<item>", "<cat>"):
                if prev == (lab, self._span_id(spans, i)):
                    continue
                prev = (lab, self._span_id(spans, i))
                norm.append(lab)
            else:
                prev = None
                norm.append(lab or t)

        numbers = [nums[k] for k in sorted(nums) if labels[k] == "<num>"]
        return {"tokens": norm, "items": items, "categories": cats, "numbers": numbers}

    @staticmethod
    def _span_id(spans, i):
        for s in spans:
            if s[0] <= i < s[1]:
                return s[0]
        return None
