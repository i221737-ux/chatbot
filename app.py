"""Web app.  python app.py  ->  customer chat: http://localhost:8000   staff screen: http://localhost:8000/staff"""
import secrets

from flask import Flask, jsonify, render_template, request, session

from engine import RestaurantBot, Session, _lock, load_orders, save_orders

app = Flask(__name__)
import os  # noqa: E402

# Set SECRET_KEY on the server so customer chat sessions survive restarts.
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(16)
bot = RestaurantBot()
sessions: dict[str, Session] = {}

import whatsapp  # noqa: E402  WhatsApp webhook at /whatsapp/webhook

whatsapp.init(bot, Session)
app.register_blueprint(whatsapp.bp)


def current():
    sid = session.get("sid")
    if sid not in sessions:
        s = Session()
        sessions[s.id] = s
        session["sid"] = s.id
        return s
    return sessions[sid]


@app.get("/")
def index():
    return render_template("chat.html", name=bot.cfg["name"])


@app.get("/staff")
def staff():
    return render_template("staff.html", name=bot.cfg["name"])


@app.get("/api/menu")
def menu():
    return jsonify(bot.menu)


@app.post("/api/chat")
def chat():
    s = current()
    reply = bot.respond(s, request.json.get("message", ""))
    return jsonify({"reply": reply, "bill": bot.bill(s.cart), "currency": bot.cfg["currency"]})


@app.get("/api/orders")
def orders():
    return jsonify(list(reversed(load_orders())))


@app.post("/api/orders/<oid>/status")
def set_status(oid):
    status = request.json.get("status")
    if status not in ("new", "preparing", "ready", "served", "resolved"):
        return jsonify({"error": "bad status"}), 400
    with _lock:
        data = load_orders()
        for o in data:
            if o["id"] == oid:
                o["status"] = status
        save_orders(data)
    return jsonify({"ok": True})


if __name__ == "__main__":
    print(f"Intent model running on: {bot.classifier.device}")
    import os
    port = int(os.environ.get("PORT", 8000))
    print(f"Customer chat: http://localhost:{port}   Staff screen: http://localhost:{port}/staff")
    app.run(host="127.0.0.1", port=port, debug=False)
