# Connecting the bot to WhatsApp (and your Instagram link)

How it works:

```
Instagram bio link (wa.me/...) -> customer's WhatsApp -> Meta servers -> tunnel -> your laptop (app.py on the RTX 4060) -> reply
```

The bot runs on **your laptop**, so the laptop and `python app.py` must be on for the bot to answer.

---

## 1. Create the Meta app (one time, about 20 min)

1. Go to **developers.facebook.com**, log in, and click **My Apps → Create App** (use case: *Other* → type: *Business*).
2. In the app, add the **WhatsApp** product.
3. Open **WhatsApp → API Setup**. You'll see:
   - a free **test phone number** (fine for trying it out; you can add up to 5 recipient numbers to message it)
   - **Phone number ID**: copy it
   - **Temporary access token**: copy it (it expires after 24 h; see step 5 for a permanent one)
4. Open **App settings → Basic** and copy the **App secret**.

## 2. Start the bot with your keys

In PowerShell, inside the `restaurant_bot` folder (replace the values; make up your own verify token):

```powershell
$env:WHATSAPP_TOKEN="EAAG..."; $env:WHATSAPP_PHONE_NUMBER_ID="1234567890"; $env:WHATSAPP_VERIFY_TOKEN="spicegarden-verify-123"; $env:WHATSAPP_APP_SECRET="abcd..."; python app.py
```

Never share these values or put them in screenshots.

## 3. Give your laptop a public HTTPS address (tunnel)

Meta can't reach `localhost`, so use Cloudflare Tunnel (free, no account needed):

```powershell
winget install --id Cloudflare.cloudflared
```

Then, in a **second** PowerShell window:

```powershell
cloudflared tunnel --url http://localhost:8000
```

It prints an address like `https://random-words.trycloudflare.com`. Note: this quick-tunnel address **changes every time** you restart cloudflared, so you'd have to update it in Meta (step 4). For a permanent address, create a free Cloudflare account and a *named tunnel*, or deploy the app to a server.

## 4. Point Meta's webhook at your bot

In the Meta app: **WhatsApp → Configuration → Webhook → Edit**

- **Callback URL:** `https://random-words.trycloudflare.com/whatsapp/webhook`
- **Verify token:** the same `WHATSAPP_VERIFY_TOKEN` you chose in step 2

Click **Verify and save**, then under **Webhook fields** subscribe to **messages**.

Test: send "hi" from your phone to the test number. The bot should reply, and placed orders appear on `http://localhost:8000/staff`.

## 5. Go live with your own business number

1. **WhatsApp → API Setup → Add phone number**: use a number that is **not** already on the WhatsApp app (or delete WhatsApp from it first).
2. Complete **Business verification** in Meta Business Settings (needed to message the public).
3. Create a **permanent token**: Business Settings → Users → **System users** → add one with the *whatsapp_business_messaging* permission → Generate token. Use it as `WHATSAPP_TOKEN`.
4. Update `WHATSAPP_PHONE_NUMBER_ID` to the new number's ID.

Pricing: customer-started chats get a free 24-hour service window in which the bot can reply. Check Meta's current WhatsApp pricing page for your country.

## 6. Instagram link

Put this in your Instagram bio, story link sticker, or a "Message" button (number with country code, no `+`, spaces or zeros in front):

```
https://wa.me/923001234567?text=Hi%20I%20want%20to%20order
```

Tapping it opens WhatsApp with "Hi I want to order" already typed, so the customer only needs to press send.
