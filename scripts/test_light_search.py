"""Verifie scripts/light_search.py (moins d'une minute). Usage : python scripts/test_light_search.py [dossier des poids]"""

import collections
import sys
import time

sys.path.insert(0, ".")

import torch

from scripts import ai_insights as game_ai
from scripts import light_search as t
from scripts.expert_bid_ab import load_game_ai
from scripts.train_free_bid import load, warm_net

load_game_ai(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame")
torch.set_grad_enabled(False)
torch.set_num_threads(1)
t.h.STATE.update(net=load(warm_net().state_dict()), tries=60, keep=8, shapes=collections.defaultdict(lambda: 1.0))
assert "bot du jeu" not in t.h.NAMES

# Les reseaux de cartes ne jouent jamais une donne simulee, et jouent encore la vraie donne.
normal, inside, calls = t.h.simulate, [False], collections.Counter()


def simulate(*args):
    inside[0] = True
    try:
        return normal(*args)
    finally:
        inside[0] = False


t.h.simulate = simulate
for net in game_ai.NETS.values():
    def act(*args, original=net.act_greedy):
        calls[inside[0]] += 1
        return original(*args)
    net.act_greedy = act
rule = game_ai.hybrid_applies
start, rows = time.time(), t.block(t.SEED + t.PART + 1)
print("%.2f s par donne ; cartes reseau, vraies donnes %d, simulees %d" % ((time.time() - start) / len(rows), calls[False], calls[True]))
assert calls[False] and not calls[True] and game_ai.hybrid_applies is rule
assert len(rows) == t.h.BLOCK and any(x[4] for r in rows for s in r["etapes"] for x in s["notees"]) and rows == t.block(t.SEED + t.PART + 1)
t.report(rows)


def fake(gain):
    return [{"bloc": t.SEED + p * t.PART + s, "habitude": n, "etapes": [{"notees": [(0, 0.5, 9.0, 1.0, gain + 0.01 * (s % 2))]}]}
            for p in (1, 2) for s in range(30) for n in t.h.NAMES]


assert [len(x) for x in t.split(fake(0.0))] == [270, 270]
assert [t.verdict(fake(g))[1] for g in (0.2, 0.0, 0.045)] == ["SUITE", "ARRET", "NON TRANCHE"]
t.report(fake(0.2))
print("OK")
