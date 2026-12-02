# Deploying to Hugging Face Spaces

GitHub (`i221737-ux/chatbot`) → GitHub Action → Hugging Face Space (Docker) → public URL

## One-time setup

1. **Create the Space**: huggingface.co → **New Space**
   - Name: `chatbot`, SDK: **Docker** → *Blank*, Hardware: **CPU basic (free)**
   - Visibility: **Public** (WhatsApp/Meta must be able to reach it; a private Space needs a login)
2. **Create a token**: huggingface.co → Settings → **Access Tokens** → *New token* → type **Write**. Copy it.
3. **Give GitHub the token**: github.com/i221737-ux/chatbot → **Settings → Secrets and variables → Actions**
   - *Secrets* tab → **New repository secret**: `HF_TOKEN` = the token
   - *Variables* tab → **New repository variable**: `HF_SPACE` = `your-hf-username/chatbot`
4. **Run the deploy**: GitHub → **Actions** → *Deploy to Hugging Face Space* → **Run workflow** (after this, every push deploys automatically).
5. **Space secrets** (in the Space → **Settings → Variables and secrets**):
   - `SECRET_KEY`: any long random string
   - WhatsApp, when ready: `WHATSAPP_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_VERIFY_TOKEN`, `WHATSAPP_APP_SECRET`

## Your URLs

- Customer chat: `https://<hf-username>-chatbot.hf.space`
- Staff screen: `https://<hf-username>-chatbot.hf.space/staff`
- WhatsApp webhook (for Meta): `https://<hf-username>-chatbot.hf.space/whatsapp/webhook`

## Things to know

- **Sleeping:** free Spaces sleep after about 48 hours without visitors; the next visit wakes them (takes about a minute).
- **Orders reset** whenever the Space restarts or redeploys (the free disk isn't permanent). Use a database before going live.
- **The staff screen is public**: anyone with the URL can see orders. Add a password before real use.
