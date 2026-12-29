"""Verifie scripts/parole_ab.py (moins d'une minute). Usage : python scripts/test_parole_ab.py [dossier des poids]"""

import sys
import time

sys.path.insert(0, ".")

from agents import expert_bot
from engine import bidding as rules
from engine.bidding import ACTION_PASS_PAROLE, Bidding, legal_action_ids_with_hand
from scripts import parole_ab as t
from scripts.expert_bid_ab import load_game_ai

load_game_ai(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame")

# Regles strictes : ni proposition derriere un Trou, ni emballage d'un joueur couche ; coupees par defaut.
every = [s * 13 + r for s in range(4) for r in (0, 5, 10)] + [12]
b = Bidding(3)
assert b.propose(0, 2) and b.apply(1, rules.ACTION_PASS) and b.apply(2, rules.ACTION_PASS)
b.active[0] = False
backs = rules._EMBALLER_BASE + 2
assert not rules.STRICT_PROPOSALS and backs in legal_action_ids_with_hand(b, 3, every)
rules.STRICT_PROPOSALS = True
assert backs not in legal_action_ids_with_hand(b, 3, every)
b.active[0] = True
assert backs in legal_action_ids_with_hand(b, 3, every)
trou = Bidding(3)
trou.emballage_entry_level = lambda suit: None
assert not rules.proposal_allowed(trou, {"action": "propose", "suit": 0}) and rules.proposal_allowed(Bidding(3), {"action": "propose", "suit": 0})

# Un proposeur a tres grosse main, a qui on passe la parole sous un Piccolo : couche avec le plafond de 9, monte sans lui.
monster = [r for r in range(4, 13)] + [25, 24, 38, 51]


def answer(params):
    b = Bidding(3)
    assert b.propose(0, 0) and b.emballer(1, 0) and b.misere(2, "piccolo")
    assert b.apply(3, rules.ACTION_PASS) or b.turn != 3
    while b.turn != 1:
        assert b.apply(b.turn, rules.ACTION_PASS)
    assert b.apply(1, ACTION_PASS_PAROLE) and b.turn == 0
    expert_bot.set_bid_params(params)
    choice = expert_bot.choose_bid(b, 0, monster)
    expert_bot.set_bid_params({})
    return choice


assert answer(t.VARIANTS["tel quel"]) == rules.ACTION_PASS and answer(t.VARIANTS["suppose 3 plis"]) != rules.ACTION_PASS

rows, count = t.chunk((t.SEED + 1_000_001, time.time() + 20))
print(len(rows), dict(count))
assert rows and all(r[1] == "tel quel" for r in rows if r[2]) and expert_bot.PAROLE_CAP is None and expert_bot.PAROLE_ASSUMED is None
t.report(rows, count)


def fake(bot, human):
    out = []
    for p in (1, 2):
        for s in range(40):
            for name in t.VARIANTS:
                out.append(["%d-%d" % (t.SEED + p * 1_000_000, s), name, False, 6, bot * (name == "suppose 2 plis") + 0.01 * (s % 2), 0.0, True, True])
            out.append(["%d-%d" % (t.SEED + p * 1_000_000, s), "tel quel", True, 6, human + 0.01 * (s % 2), 0.0, True, True])
    return out


assert t.verdict(fake(1.0, -1.0)) == ("suppose 2 plis", {"bot proposeur": "GAGNE", "joueur proposeur": "PERD"})
print("OK")
