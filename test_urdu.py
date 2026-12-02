"""Scripted Roman Urdu and Urdu-script conversations."""
from engine import RestaurantBot, Session

bot = RestaurantBot()
scripts = {
    "Roman Urdu": ["salam bhai", "drinks dikhao", "mujhe do zinger aur ek coke chahiye", "teen naan bhi daal do",
                   "biryani kitne ki hai", "ek naan hata do", "bill kitna hua", "order confirm kar do", "haan ji",
                   "kab tak khule ho"],
    "Urdu": ["السلام علیکم", "مینو دکھائیں", "مجھے دو بریانی اور ایک لسی چاہیے", "تین نان دے دیں", "کوک ہٹا دیں",
             "زنگر برگر کتنے کا ہے", "بل دے دیں", "آرڈر کنفرم کر دیں", "جی ہاں", "کھانا ٹھنڈا تھا"],
}
for title, msgs in scripts.items():
    s = Session()
    print(f"================ {title} ================")
    for m in msgs:
        r = bot.respond(s, m)
        log = s.log[-1]
        print(f"YOU: {m}\n  [{log['intent']} {log['conf']:.2f} lang={log['lang']}]\nBOT: {r[:300]}\n")
