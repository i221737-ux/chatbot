# Deploying for free on Render

GitHub (`i221737-ux/chatbot`) → Render (free web service) → public URL. Every push to `main` redeploys.

The server doesn't need PyTorch or a GPU: `models/intent_model.npz` runs in plain NumPy and gives
the same answers as the PyTorch model. Train on your laptop with `python train.py` (it writes both files),
commit, push, and Render picks it up.

## One-time setup

1. Sign up at **render.com** with **"Sign in with GitHub"** (no card needed for the free plan).
2. **New → Blueprint** → choose the `i221737-ux/chatbot` repo → Render reads `render.yaml` → **Apply**.
   - When asked for the WhatsApp values, you can leave them empty until you set up WhatsApp.
3. Wait for the build (2–3 minutes). Your URLs:
   - Customer chat: `https://spice-garden-chatbot.onrender.com` (Render shows the exact URL)
   - Staff screen: `.../staff`
   - WhatsApp webhook for Meta: `.../whatsapp/webhook`

## Free plan limits

- **Sleeps after ~15 minutes idle.** The next visitor or WhatsApp message wakes it (~30–60 s first reply).
- **Orders reset** on every restart/redeploy (free disk isn't permanent). Use a database before going live.
- **The staff screen is public**: anyone with the URL can see orders. Add a password before real use.
