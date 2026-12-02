"""Vocabulary + subword hashing shared by the PyTorch model (training) and the NumPy model (serving)."""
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
