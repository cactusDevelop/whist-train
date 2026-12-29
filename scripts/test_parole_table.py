"""Verifie scripts/parole_table.py (moins d'une minute). Usage : python scripts/test_parole_table.py [dossier des poids]"""

import random
import sys
import time

sys.path.insert(0, ".")

from agents import expert_bot
from engine.trou import detect_trou
from engine.whisted import deal_whisted, is_jeu_blanc
from scripts import parole_ab as ab
from scripts import parole_table as t
from scripts.expert_bid_ab import load_game_ai

load_game_ai(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame")

# Sans regle, exactement l'enchere d'aujourd'hui ; avec une regle, plus aucun abandon d'un bot qui pouvait passer la parole.
rng, changed = random.Random(8), 0
for profile in ("joueur_1027", "joueur_0927", "bruite25"):
    ab.HUMAN = expert_bot.PROFILES[profile]
    for _ in range(40):
        hands, human = deal_whisted(None, 0, rng), rng.randrange(4)
        if is_jeu_blanc(hands):
            continue
        trou = detect_trou(hands)
        b, log = t.auction(hands, 0, trou, human, None)
        ref = ab.auction(hands, 0, trou, human)[0]
        assert (b.locked_contract, b.general_pass) == (ref.locked_contract, ref.general_pass)
        changed += t.auction(hands, 0, trou, human, "niveau")[1] != log
assert changed
rows = t.chunk((t.SEED + 1_000_001, time.time() + 8))
assert {r[1] for r in rows} == set(t.pa.RULES) and any(r[3] for r in rows)
t.report([{"human": "bruite25", "rows": rows + [["x" + r[0], *r[1:]] for r in rows]}])
print("OK")
