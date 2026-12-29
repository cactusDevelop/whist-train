"""Verifie scripts/next_version.py (moins d'une minute). Usage : python scripts/test_next_version.py [dossier des poids]"""

import random
import sys
import time

sys.path.insert(0, ".")

from engine.trou import detect_trou
from engine.whisted import deal_whisted, is_jeu_blanc
from scripts import next_version as t
from scripts import parole_table
from scripts.expert_bid_ab import load_game_ai

load_game_ai(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame")
rng, differ = random.Random(12), {a: 0 for a in t.ARMS}
for _ in range(150):
    hands, human = deal_whisted(None, 0, rng), rng.randrange(4)
    if is_jeu_blanc(hands):
        continue
    trou = detect_trou(hands)
    logs = {a: t.auction(hands, 0, trou, human, a)[1] for a in t.ARMS}
    # Avec routage : exactement les tables deja mesurees, sans et avec la regle.
    assert logs["routage seul"] == parole_table.auction(hands, 0, trou, human, None)[1]
    assert logs[t.NEXT] == parole_table.auction(hands, 0, trou, human, "niveau, au minimum")[1]
    for a in t.ARMS:
        differ[a] += logs[a] != logs[t.NOW]
assert differ[t.NOW] == 0 and all(n for a, n in differ.items() if a != t.NOW), differ
rows = t.chunk((t.SEED + 1_000_001, time.time() + 8))
assert {r[1] for r in rows} == set(t.ARMS)
t.report([{"human": "joueur_1027", "rows": rows + [["x" + r[0], *r[1:]] for r in rows]}])
print("OK", differ)
