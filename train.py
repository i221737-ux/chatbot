"""Train the intent Transformer from scratch on your local GPU.

Usage:  python train.py
Output: models/intent_model.pt
"""
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from model import IntentTransformer, Vocab
from nlu import tokenize

ROOT = Path(__file__).parent
random.seed(42)
torch.manual_seed(42)

PREFIXES = ["", "", "", "please ", "can you ", "hey ", "ok ", "um ", "so ", "excuse me ", "hi ", "bro ",
            "bhai ", "yaar ", "zara ", "acha ", "جی ", "بھائی ", "ذرا "]
SUFFIXES = ["", "", "", " please", " thanks", " now", " pls", " quickly", " bro", " thank you",
            " bhai", " yaar", " jaldi", " plz", " پلیز", " بھائی", " جلدی"]
SAMPLES_PER_INTENT = 900


def typo(word: str) -> str:
    if len(word) < 4 or word.startswith("<"):
        return word
    i = random.randrange(len(word) - 1)
    op = random.choice(["swap", "drop", "dup"])
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "drop":
        return word[:i] + word[i + 1:]
    return word[:i] + word[i] + word[i:]


def augment(text: str) -> list[str]:
    toks = tokenize(random.choice(PREFIXES) + text + random.choice(SUFFIXES))
    out = []
    for t in toks:
        r = random.random()
        if r < 0.05 and len(toks) > 2 and not t.startswith("<"):
            continue                      # word dropout
        out.append(typo(t) if r > 0.93 else t)
    return out or toks


def build_dataset():
    intents = json.loads((ROOT / "data" / "intents.json").read_text(encoding="utf-8"))
    urdu_file = ROOT / "data" / "intents_urdu.json"   # Roman Urdu + Urdu script phrases
    if urdu_file.exists():
        for name, pats in json.loads(urdu_file.read_text(encoding="utf-8")).items():
            intents[name] = intents.get(name, []) + pats
    labels = sorted(intents)
    train = []
    for li, name in enumerate(labels):
        for _ in range(SAMPLES_PER_INTENT):
            train.append((augment(random.choice(intents[name])), li))
        if name == "out_of_scope":           # random gibberish -> out_of_scope
            letters = "abcdefghijklmnopqrstuvwxyz"
            for _ in range(SAMPLES_PER_INTENT):
                words = ["".join(random.choices(letters, k=random.randint(2, 8))) for _ in range(random.randint(1, 5))]
                train.append((words, li))
    # Test set: realistic customer messages NOT in the training patterns.
    # Run them through the real entity extractor, exactly like the live bot.
    from nlu import EntityExtractor, load_menu
    ext = EntityExtractor(load_menu())
    tests = json.loads((ROOT / "data" / "test.json").read_text(encoding="utf-8"))
    val = [(ext.extract(text)["tokens"], labels.index(intent)) for text, intent in tests]
    return labels, train, val


def to_tensor(data, vocab, device):
    x = torch.tensor([vocab.encode(t) for t, _ in data], device=device)
    g = torch.tensor([vocab.encode_ngrams(t) for t, _ in data], device=device)
    y = torch.tensor([l for _, l in data], device=device)
    return x, g, y


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")

    labels, train, val = build_dataset()
    vocab = Vocab([t for toks, _ in train for t in toks])
    print(f"Intents: {len(labels)} | vocab: {len(vocab)} | train: {len(train)} | val: {len(val)}")

    xtr, gtr, ytr = to_tensor(train, vocab, device)
    xva, gva, yva = to_tensor(val, vocab, device)

    model = IntentTransformer(len(vocab), len(labels)).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    epochs, bs = 25, 128
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * ((len(xtr) + bs - 1) // bs))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best, t0 = 0.0, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr), device=device)
        total = 0.0
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = loss_fn(model(xtr[idx], gtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            acc = (model(xva, gva).argmax(-1) == yva).float().mean().item()
        print(f"epoch {ep:2d}  loss {total / len(xtr):.4f}  val_acc {acc:.3f}")
        if acc >= best:
            best = acc
            (ROOT / "models").mkdir(exist_ok=True)
            torch.save({"state": model.state_dict(), "vocab": vocab.itos, "labels": labels}, ROOT / "models" / "intent_model.pt")
    print(f"Done in {time.time() - t0:.1f}s. Best val accuracy on unseen phrasings: {best:.3f}")
    from model_numpy import export   # NumPy copy of the weights, used on servers without PyTorch
    export(ROOT / "models" / "intent_model.pt", ROOT / "models" / "intent_model.npz")
    print("Exported models/intent_model.npz for deployment")


if __name__ == "__main__":
    main()
