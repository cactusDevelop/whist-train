"""Verifie l'apprentissage de scripts/train_card.py (fit_role) sur des notes inventees. Usage : python scripts/test_card_fit.py"""

import sys

sys.path.insert(0, ".")

import numpy as np

from agents import card_corrector as cc
from engine.cards import NUM_CARDS
from scripts import train_card as t

# Apprentissage : un gain qui depend de l'observation est trouve ; un pur bruit ne change rien de bon ni de mauvais.
def fake(signal, n=6000):
    r = np.random.default_rng(1)
    d = {"x": np.zeros((n, cc.INPUT_DIM), np.float16), "mask": np.zeros((n, NUM_CARDS), bool), "base": np.zeros(n, np.int64),
         "ess": np.full(n, 40.0), "donne": np.arange(n) // 2}
    d["mask"][:, :5] = True
    d["x"][:, :20] = r.integers(0, 2, (n, 20))
    d["x"][:, cc.OBS_DIM] = 1
    d["gain"] = np.where(d["mask"], r.normal(0, 3, (n, NUM_CARDS)), 0).astype(np.float32)
    d["gain"][:, 3] += np.where(d["x"][:, 7] == 1, 4, -4) * signal
    d["gain"][:, 0] = 0
    d["reussite"] = d["gain"] / 100
    return d


_, threshold, good = t.fit_role(fake(1), epochs=30)
assert threshold is not None and good["points"][0] > 1.5 and 0.35 < good["change"] < 0.65, good
_, _, part = t.fit_role(fake(1), epochs=5, share=0.25)
assert part["n"] == good["n"] and part["perte"] > good["perte"], (part, good)  # meme jugement, moins de notes
_, _, turned = t.fit_role(fake(1), epochs=2, colours=True)
assert turned["n"] == good["n"]
_, threshold, bad = t.fit_role(fake(0), epochs=30)
assert threshold is None or abs(bad["points"][0]) < 3 * bad["points"][1] + 0.05, bad
print("OK")
