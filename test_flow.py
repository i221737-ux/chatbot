"""Scripted end-to-end conversation to check ordering + billing."""
from engine import RestaurantBot, Session, ORDERS_FILE

bot, s = RestaurantBot(), Session()
script = [
    "hi", "show me the drinks", "i want 2 zingr burgers and a coke", "add 3 naan and one chicken karahi",
    "how much is the biryani", "remove 1 naan", "whats in my cart", "bill please", "i want a pizza",
    "confirm my order", "yes", "my food is cold", "blah qwerty", "asdf zzz",
]
for m in script:
    r = bot.respond(s, m)
    print(f"YOU: {m}\n  [{s.log[-1]['intent']} {s.log[-1]['conf']:.2f}]\nBOT: {r}\n")
print("orders file:", ORDERS_FILE.read_text(encoding="utf-8")[:400])
