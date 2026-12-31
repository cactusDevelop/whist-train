"""Verifie scripts/card_blunders.py. Usage : python scripts/test_card_blunders.py [dossier des poids]"""

import collections
import random
import sys

sys.path.insert(0, ".")

import torch

from engine.bidding import Bidding
from engine.cards import suit_of
from engine.misere import new_misere_deal
from scripts import card_blunders as t
from scripts import train_free_bid
from scripts.expert_bid_ab import load_game_ai

load_game_ai(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame")
torch.set_grad_enabled(False)
torch.set_num_threads(1)
train_free_bid.CURRENT_BOTS = True
t.m.STATE["shapes"] = collections.defaultdict(lambda: 1.0)
LEAD, UNDER, OVER = 1, 0, 10  # 3, 2 et Dame d'une meme couleur (rang 0 = 2)


def spot(kind):
    """Le declarant (siege 3) a le 2 et la Dame de la couleur entamee au 3 ; le siege 2 n'en a pas."""
    rest = [c for c in range(52) if c not in (LEAD, UNDER, OVER)]
    clubs, others = [c for c in rest if suit_of(c) == 0], [c for c in rest if suit_of(c) != 0]
    mine = [c for c in others if c % 13 < 6][:11]
    others = [c for c in others if c not in mine]
    hands = [clubs[:5] + others[:8], [LEAD] + clubs[5:] + others[8:15], others[15:28], [UNDER, OVER] + mine]
    assert sorted(c for h in hands for c in h) == list(range(52))
    g = new_misere_deal(hands, [3], kind, 1)
    g.step(1, LEAD)
    g.step(2, hands[2][0])
    return g


# Garde-fou du jeu : dessous si possible ; au Piccolo seulement apres un premier pli.
g = spot("grande")
assert t.duck(g, 3, OVER) == UNDER and t.duck(g, 3, UNDER) == UNDER
p = spot("piccolo")
assert t.duck(p, 3, OVER) == OVER
p.tricks_won[3] = 1
assert t.duck(p, 3, OVER) == UNDER

# La faute signalee est vue : 1er pli, declarant, carte fournie. La bonne carte n'est pas accusee.
contract = {"type": "misere", "kind": "grande", "declarers": [3]}
t.SCREEN, t.CONFIRM, t.TRIES, t.TRIES_CONFIRM = 20, 40, 80, 160
found, _, _ = t.judge(g, 3, contract, {3}, "decl", {"mauvaise": OVER, "bonne": UNDER}, [], {}, random.Random(1))
assert found["mauvaise"] and found["mauvaise"][0] == UNDER and found["bonne"] is None, found

# Un monde repete ne compte pas comme plusieurs.
assert t.effective([[1], [1], [2], [2]]) == 2 and t.effective([[1]] * 9) == 1

# Un monde garde la main du siege, les cartes jouees et les renonces.
for hands in t.worlds(g, 3, [], {}, 20, 80, random.Random(2))[0]:
    assert sorted(hands[3]) == sorted(g.hands[3]) and not any(suit_of(c) == 0 for c in hands[2])
    assert sorted([c for h in hands for c in h] + [c for _, c in g.play_log]) == list(range(52))

# Petite Misere : les ecarts caches ne cassent pas le tirage.
q = new_misere_deal([list(range(s, 52, 4)) for s in range(4)], [3], "petite", 0)
for s in range(4):
    q.step(s, q.hands[s][0])
assert all([len(h) for h in w] == [12] * 4 for w in t.worlds(q, 3, [], {}, 5, 20, random.Random(3))[0])

# Suite par lots = suite carte par carte.
one, many = spot("grande"), [spot("grande"), spot("grande")]
while not one.done:
    one.step(one.turn, t.game_card(one, contract))
t.finish_game(many, contract)
assert all(x.play_log == one.play_log for x in many)
print("OK")
