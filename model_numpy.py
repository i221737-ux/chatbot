"""NumPy-only forward pass of IntentTransformer (model.py), for servers without PyTorch.

Same math as model.py in eval mode (no dropout). Weights come from models/intent_model.npz,
which train.py / export_numpy.py writes from the PyTorch checkpoint.
"""
import json
import math
from pathlib import Path

import numpy as np

from model_vocab import MAX_LEN, Vocab

_erf = np.vectorize(math.erf, otypes=[np.float32])


def layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def gelu(x):  # exact GELU, as nn.GELU()
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def linear(x, W, b):
    return x @ W.T + b


def softmax(x, axis=-1):
    x = x - x.max(axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis, keepdims=True)


class NumpyIntentModel:
    def __init__(self, path: Path):
        data = np.load(path, allow_pickle=False)
        self.w = {k: data[k].astype(np.float32) for k in data.files if k != "meta"}
        meta = json.loads(str(data["meta"]))
        self.labels, self.n_heads = meta["labels"], meta["n_heads"]
        self.n_layers = meta["n_layers"]
        self.vocab = Vocab([])
        self.vocab.itos = meta["vocab"]
        self.vocab.stoi = {w: i for i, w in enumerate(self.vocab.itos)}

    def logits(self, tokens):
        w, h = self.w, self.n_heads
        ids = np.array(self.vocab.encode(tokens))                       # (T,)
        ngrams = np.array(self.vocab.encode_ngrams(tokens))             # (T, K)
        pad = ids == 0

        sub_table = w["sub.weight"].copy()
        sub_table[0] = 0.0                                               # padding_idx=0 contributes nothing
        n_count = np.maximum((ngrams > 0).sum(-1, keepdims=True), 1)
        sub = sub_table[ngrams].sum(1) / n_count
        x = w["tok.weight"][ids] + sub + w["pos.weight"][:MAX_LEN]       # (T, D)

        T, D = x.shape
        dk = D // h
        for i in range(self.n_layers):
            p = f"blocks.{i}."
            y = layer_norm(x, w[p + "ln1.weight"], w[p + "ln1.bias"])
            qkv = linear(y, w[p + "attn.qkv.weight"], w[p + "attn.qkv.bias"]).reshape(T, 3, h, dk)
            q, k, v = (qkv[:, j].transpose(1, 0, 2) for j in range(3))  # (h, T, dk)
            scores = q @ k.transpose(0, 2, 1) / math.sqrt(dk)
            scores[:, :, pad] = -np.inf
            att = softmax(scores) @ v                                    # (h, T, dk)
            x = x + linear(att.transpose(1, 0, 2).reshape(T, D), w[p + "attn.out.weight"], w[p + "attn.out.bias"])
            y = layer_norm(x, w[p + "ln2.weight"], w[p + "ln2.bias"])
            y = linear(gelu(linear(y, w[p + "ff.0.weight"], w[p + "ff.0.bias"])), w[p + "ff.3.weight"], w[p + "ff.3.bias"])
            x = x + y
        x = layer_norm(x, w["ln.weight"], w["ln.bias"])
        keep = (~pad)[:, None].astype(np.float32)
        pooled = (x * keep).sum(0) / max(keep.sum(), 1.0)
        return linear(pooled, w["head.weight"], w["head.bias"])

    def predict(self, tokens):
        probs = softmax(self.logits(tokens))
        i = int(probs.argmax())
        return self.labels[i], float(probs[i])


def export(ckpt_path: Path, out_path: Path, n_heads=4):
    """Convert the PyTorch checkpoint to a NumPy .npz (needs torch, run locally)."""
    import torch
    ckpt = torch.load(ckpt_path, map_location="cpu")
    arrays = {k: v.float().numpy() for k, v in ckpt["state"].items()}
    n_layers = len({k.split(".")[1] for k in arrays if k.startswith("blocks.")})
    meta = {"labels": ckpt["labels"], "vocab": ckpt["vocab"], "n_heads": n_heads, "n_layers": n_layers}
    np.savez_compressed(out_path, meta=np.array(json.dumps(meta, ensure_ascii=False)), **arrays)
