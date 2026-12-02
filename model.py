"""A small Transformer encoder for intent classification, written from scratch in PyTorch."""
import math

import torch
import torch.nn as nn

PAD, UNK = "<pad>", "<unk>"
MAX_LEN = 32
N_BUCKETS = 20000   # hashed character n-gram buckets
MAX_NGRAMS = 16     # per word


def char_ngrams(word: str) -> list[int]:
    """fastText-style subwords: 'bill' -> '<bi','bil','ill','ll>', ... hashed to buckets (id 0 = pad)."""
    if word.startswith("<") and word.endswith(">"):
        return []
    w = f"<{word}>"
    grams = [w[i:i + n] for n in (3, 4) for i in range(len(w) - n + 1)][:MAX_NGRAMS]
    out = []
    for g in grams:  # stable hash (python's hash() is randomized per run)
        h = 2166136261
        for c in g.encode():
            h = ((h ^ c) * 16777619) & 0xFFFFFFFF
        out.append(1 + h % (N_BUCKETS - 1))
    return out


class Vocab:
    def __init__(self, words: list[str]):
        self.itos = [PAD, UNK, "<item>", "<cat>", "<num>"] + sorted(set(words) - {PAD, UNK, "<item>", "<cat>", "<num>"})
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, tokens: list[str]) -> list[int]:
        ids = [self.stoi.get(t, 1) for t in tokens][:MAX_LEN]
        return ids + [0] * (MAX_LEN - len(ids))

    def encode_ngrams(self, tokens: list[str]) -> list[list[int]]:
        rows = [(char_ngrams(t) + [0] * MAX_NGRAMS)[:MAX_NGRAMS] for t in tokens[:MAX_LEN]]
        return rows + [[0] * MAX_NGRAMS] * (MAX_LEN - len(rows))

    def __len__(self):
        return len(self.itos)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.h, self.dk = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):  # x: (B, T, D), pad_mask: (B, T) True=pad
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)          # (B, h, T, T)
        scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        attn = self.drop(scores.softmax(-1))
        return self.out((attn @ v).transpose(1, 2).reshape(B, T, D))


class EncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        x = x + self.drop(self.attn(self.ln1(x), pad_mask))
        return x + self.drop(self.ff(self.ln2(x)))


class IntentTransformer(nn.Module):
    def __init__(self, vocab_size, n_classes, d_model=128, n_heads=4, n_layers=3, d_ff=256, dropout=0.15):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.sub = nn.EmbeddingBag(N_BUCKETS, d_model, mode="sum", padding_idx=0)
        self.pos = nn.Embedding(MAX_LEN, d_model)
        self.word_drop = 0.25  # during training, randomly hide whole-word ids -> forces use of subwords
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, ids, ngrams):  # ids: (B, T), ngrams: (B, T, K)
        pad_mask = ids == 0
        if self.training:
            hide = (torch.rand_like(ids, dtype=torch.float) < self.word_drop) & (ids > 4)
            ids = ids.masked_fill(hide, 1)  # -> <unk>
        B, T, K = ngrams.shape
        n_count = (ngrams > 0).sum(-1, keepdim=True).clamp(min=1).float()
        sub = self.sub(ngrams.view(B * T, K)).view(B, T, -1) / n_count
        pos = torch.arange(T, device=ids.device)
        x = self.emb_drop(self.tok(ids) + sub + self.pos(pos))
        for blk in self.blocks:
            x = blk(x, pad_mask)
        x = self.ln(x)
        keep = (~pad_mask).unsqueeze(-1).float()
        pooled = (x * keep).sum(1) / keep.sum(1).clamp(min=1)   # mean over real tokens
        return self.head(pooled)
