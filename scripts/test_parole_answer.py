"""Verifie scripts/parole_answer.py (moins d'une minute). Usage : python scripts/test_parole_answer.py [dossier des poids]"""

import copy
import random
import sys
import time

sys.path.insert(0, ".")

from engine.trou import detect_trou
from engine.whisted import deal_whisted, is_jeu_blanc
from scripts import parole_ab as ab
from scripts import parole_answer as t
from scripts.expert_bid_ab import load_game_ai

load_game_ai(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame")

# Exemple de l'utilisateur : l'emballeur monte 3 fois (8 -> 11), il montre 6 plis ; 6 plis en main montent a 12, 5 plis ne depassent pas 11.
assert t.answers(11, 6, 0, "niveau") == 12 and t.respond("niveau", (t.PLAYER, 11, 12, 6, 0)) == 12 and t.respond("niveau", (t.PLAYER, 11, 12, 5, 0)) == t.PASS
assert t.respond("3 plis", (t.NEW, 9, 10, 7, 0)) == 10 and t.respond("niveau", (t.NEW, 9, 10, 5, 1)) == 10
assert t.respond("niveau, longueur comptee 1 de moins", (t.NEW, 9, 10, 5, 1)) == t.PASS and t.respond("3 plis, 2 des 9 en main", (t.NEW, 9, 10, 9, 0)) == 11
assert t.respond("niveau", (t.NEW, 9, 10, 9, 0)) == 13 and t.respond("niveau, au minimum", (t.NEW, 9, 10, 9, 0)) == 10
assert t.respond("niveau, au minimum", (t.NEW, 9, 10, 5, 0)) == t.PASS and t.respond("niveau, au minimum, 1 pli manquant", (t.NEW, 9, 10, 5, 0)) == 10

# Rejouer une parole deja passee sans rien imposer redonne exactement l'enchere d'aujourd'hui, pour un bot comme pour un joueur.
rng, seen, end = random.Random(4), {}, time.time() + 25
while time.time() < end and not (seen.get(t.SAID, 0) > 4 and seen.get(t.PLAYER, 0) > 1):
    hands, human = deal_whisted(None, 0, rng), rng.randrange(4)
    if is_jeu_blanc(hands):
        continue
    ref, after, kind, pair = t.first_parole(hands, 0, detect_trou(hands), human)
    if kind in (t.SAID, t.PLAYER):
        again = t.finish(copy.deepcopy(after), hands, human, pair, t.NATURAL)
        assert (again.locked_contract, again.general_pass) == (ref.locked_contract, ref.general_pass)
    if kind is not None:
        seen[kind] = seen.get(kind, 0) + 1
        cell = t.cell_of(after, kind, pair, hands)
        assert cell[3] >= 0 and cell[4] >= 0 and cell[2] > cell[1]
print(seen)
assert {t.NEW, t.SAID} <= set(seen)

part = t.chunk((t.SEED + 1_000_001, time.time() + 15))
assert part["cells"]
t.report(t.load([part]))
t.final(t.load([part]))

# Totaux faits a la main : la bonne regle est choisie et le tableau trouve la meilleure reponse.
cells = [[t.NEW, 9, 10, 6, 0, a, 300, g * 300, 0, 0, 0, 0, 0] for a, g in ((0, 0.0), (10, 5.0), (11, -1.0), (12, -2.0), (13, -3.0))]
parts = t.load([{"seed": t.SEED + p * 1_000_000 + i, "deals": 1, "cells": cells} for p in (1, 2) for i in range(4)])
assert t.gain(parts, (t.NEW,), "niveau")[0] == 5.0 and t.gain(parts, (t.NEW,), "3 plis")[0] == 0.0 and t.table_of(parts, (t.NEW,)) == {(9, 10, 6, 0): 10}
print("OK")
