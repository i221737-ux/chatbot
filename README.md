# Spice Garden – Restaurant Chatbot (built from scratch)

## Deployment (free, Render)
The server runs the trained model with plain NumPy, so it needs no PyTorch or GPU and fits a free plan.
Setup is described in `DEPLOY.md`. Every push to `main` redeploys automatically.

| File | Purpose |
|---|---|
| `data/menu.json` | Menu, prices, tax/discount, hours. Edit this to change the restaurant. No retraining needed. |
| `data/intents.json` | Training phrases for each intent. Add phrases here, then retrain. |
| `data/intents_urdu.json` | Roman Urdu + Urdu-script training phrases (merged in at training time). |
| `i18n.py` | Bot replies in English, Urdu script and Roman Urdu. The bot replies in whichever language the customer writes in. |
| `test_urdu.py` | Scripted Roman Urdu and Urdu conversations. |
| `data/test.json` | Unseen customer messages used to measure accuracy. |
| `nlu.py` | Finds dishes, categories and quantities (typo-tolerant). |
| `model_numpy.py` | Same model in pure NumPy, used on the server. `train.py` exports `models/intent_model.npz` for it. |
| `model.py` | Transformer encoder + subword embeddings, written from scratch in PyTorch. |
| `train.py` | Trains the model on your GPU (~1 min) and saves it to `models/intent_model.pt`. |
| `engine.py` | Cart, bill (discount + tax), order placement, staff handoff. |
| `app.py` | Web app: customer chat at `/`, kitchen/staff screen at `/staff`. |
| `whatsapp.py` | WhatsApp Cloud API webhook (`/whatsapp/webhook`). Setup steps are in `WHATSAPP_SETUP.md`. |
| `test_whatsapp.py` | Simulates WhatsApp messages locally, without sending anything. |
| `cli.py` | Chat in the terminal (`--debug` shows intent + confidence). |

## Run
```
python train.py      # retrain after editing intents.json
python app.py        # http://localhost:8000  and  http://localhost:8000/staff
```
Placed orders and help requests are saved in `data/orders.json`.
