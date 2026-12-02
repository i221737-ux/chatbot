"""Chat with the bot in the terminal:  python cli.py   (add --debug to see intents)"""
import sys

from engine import RestaurantBot, Session

bot, s = RestaurantBot(), Session()
debug = "--debug" in sys.argv
print("Bot ready (type 'quit' to exit)\n")
while True:
    msg = input("You: ")
    if msg.strip().lower() in ("quit", "exit"):
        break
    reply = bot.respond(s, msg)
    if debug:
        print(f"   [{s.log[-1]['intent']} {s.log[-1]['conf']:.2f}]")
    print("Bot:", reply.replace("**", ""), "\n")
