"""Verifie scripts/bluff_ceiling.py (environ une minute). Usage : python scripts/test_bluff_ceiling.py [dossier des poids]"""

import collections
import sys

sys.path.insert(0, ".")

import torch

from scripts import bluff_ceiling as c
from scripts.expert_bid_ab import load_game_ai
from scripts.train_free_bid import load, warm_net


def fake(seed, kind, up, down):
    """Cas invente : monter rapporte `up`, se coucher `down` a l'IA (siege 1), l'humain est au siege 0."""
    return (c.PROFILES[0], seed, kind, "3-2", 1, 0, 0.0, {c.KEEP: [0, 0, 0, 0], "monter": [0, up, 0, 0], "se coucher": [0, down, 0, 0]})


# Honnete : se coucher vaut 3, monter 0. Bluff : monter 6, se coucher 0. Regle fixe (taux moyen 0.5) : egalite a 3, departagee par 6.2.
blocks = list(range(40))
rows = [x for s in blocks for x in (fake(s, "honnete", 0, 3), fake(s, "bluff", 6.2, 0))]
t = c.ceiling(rows, blocks)
unit = 1 / c.BLOCK / 3
assert abs(t[0.0][0][0] - 3 * unit) < 1e-9 and abs(t[0.0][1][0]) < 1e-9  # sans bluff : savoir vaut 3, la regle fixe rien
assert abs(t[1.0][0][0]) < 1e-9 and abs(t[1.0][1][0] - 6.2 * unit) < 1e-9
assert abs(t[1.0][2][0] - 3 * unit) < 1e-9  # sait que c'est un bluff : couche sur l'honnete en plus
assert c.verdict([t]) == "ARRET"
assert c.verdict([{r: [(0.2, 0.01)] for r in c.RATES}]) == "SUITE" and c.verdict([{r: [(0.05, 0.01)] for r in c.RATES}]) == "NON TRANCHE"

load_game_ai(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame")
torch.set_grad_enabled(False)
torch.set_num_threads(1)
c.STATE["net"] = load(warm_net().state_dict())
parts = [c.block(s) for s in (2, 3)]
real = [r for x in parts for r in x[1]]
kinds = collections.Counter(r[2] for r in real)
assert kinds["honnete"] and kinds["bluff"], kinds
for r in real:
    assert r[4] != r[5] and set(r[7]) > {c.KEEP}
    assert all(abs(sum(p)) < 1e-6 for p in r[7].values())  # somme nulle a la table
assert any(any(c.gains(r).values()) for r in real)
c.report(real, [x[0] for x in parts], sum((collections.Counter(x[2]) for x in parts), collections.Counter()))
print("OK")
