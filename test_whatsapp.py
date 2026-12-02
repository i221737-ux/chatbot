"""Simulates Meta's webhook calls locally (no real WhatsApp messages are sent)."""
import hashlib, hmac, json, os, time

os.environ.update(WHATSAPP_VERIFY_TOKEN="test-verify", WHATSAPP_APP_SECRET="test-secret")
import app as webapp
import whatsapp

sent = []
whatsapp.send_text = lambda to, body: sent.append((to, body))
c = webapp.app.test_client()

# 1) webhook verification handshake
r = c.get("/whatsapp/webhook?hub.mode=subscribe&hub.verify_token=test-verify&hub.challenge=12345")
print("verify ok:", r.status_code, r.data)
print("verify wrong token:", c.get("/whatsapp/webhook?hub.mode=subscribe&hub.verify_token=bad&hub.challenge=1").status_code)


def post(text, sender="923001234567", mid=None, sign=True, msg_type="text"):
    msg = {"from": sender, "id": mid or f"wamid.{time.time_ns()}", "type": msg_type}
    if msg_type == "text":
        msg["text"] = {"body": text}
    body = json.dumps({"entry": [{"changes": [{"value": {"messages": [msg]}}]}]}).encode()
    sig = "sha256=" + hmac.new(b"test-secret", body, hashlib.sha256).hexdigest() if sign else "sha256=bad"
    return c.post("/whatsapp/webhook", data=body, headers={"Content-Type": "application/json", "X-Hub-Signature-256": sig})


print("unsigned request:", post("hi", sign=False).status_code)
for m in ["salam", "mujhe do zinger aur ek coke chahiye", "bill kitna hua", "order confirm kar do", "haan"]:
    post(m)
post("hi there", sender="923119999999")        # second customer, separate cart
post("x", mid="dup-1"); post("x", mid="dup-1")  # Meta retry of the same message
post(None, msg_type="audio")                     # voice note
time.sleep(3)
for to, body in sent:
    print(f"--> {to}: {body[:160]!r}")
print("orders:", [(o["id"], o["session"], o["total"]) for o in whatsapp._bot and webapp.load_orders() if o["type"] == "order"])
