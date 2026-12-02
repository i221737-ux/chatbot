"""Checks the NumPy model gives the same answers as the PyTorch model (run locally, needs torch)."""
import json
import time
from pathlib import Path

import numpy as np

from engine import TorchIntentClassifier
from model_numpy import NumpyIntentModel, export
from nlu import EntityExtractor, load_menu

ROOT = Path(__file__).parent
export(ROOT / "models" / "intent_model.pt", ROOT / "models" / "intent_model.npz")
tm, nm = TorchIntentClassifier(), NumpyIntentModel(ROOT / "models" / "intent_model.npz")
tm.model.cpu(); tm.device = "cpu"
ext = EntityExtractor(load_menu())
tests = json.loads((ROOT / "data" / "test.json").read_text(encoding="utf-8"))
same, max_diff, correct = 0, 0.0, 0
t0 = time.time()
for text, gold in tests:
    toks = ext.extract(text)["tokens"]
    (li, lc), (ni, nc) = tm.predict(toks), nm.predict(toks)
    same += li == ni
    correct += ni == gold
    max_diff = max(max_diff, abs(lc - nc))
print(f"same intent: {same}/{len(tests)} | max confidence diff: {max_diff:.2e} | numpy accuracy: {correct}/{len(tests)}")
print(f"numpy speed: {(time.time() - t0) / len(tests) * 1000:.1f} ms per message (both models)")
print(f"npz size: {(ROOT / 'models' / 'intent_model.npz').stat().st_size / 1e6:.1f} MB")
