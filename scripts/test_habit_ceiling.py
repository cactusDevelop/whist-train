"""Verifie scripts/habit_ceiling.py (environ une minute). Usage : python scripts/test_habit_ceiling.py [dossier des poids]"""

import collections
import random
import sys
import time

sys.path.insert(0, ".")

import torch

from agents import expert_bot
from engine.bidding import Bidding
from scripts import habit_ceiling as h
from scripts.expert_bid_ab import load_game_ai
from scripts.train_free_bid import deals, load, warm_net

load_game_ai(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame")
torch.set_grad_enabled(False)
torch.set_num_threads(1)
net = load(warm_net().state_dict())
h.STATE.update(net=net, tries=60, keep=8, shapes=collections.defaultdict(lambda: 1.0))

# Chaque habitude change des annonces, dans le bon sens, et les reglages du bot sont rendus intacts.
defaults = {k: getattr(expert_bot, k) for k in ("PROPOSE_MIN", "RAISE_MARGIN", "SOLO_MIN", "MISERE_SLACK_MAX", "_misere_kinds_cached")}
source, kinds, differ = deals(random.Random(7)), collections.defaultdict(collections.Counter), collections.Counter()
for n in range(200):
    hands, dealer, trou = source.send(None) if n else next(source)
    if trou is not None:
        continue
    said = {}
    for name in h.NAMES:
        log = []
        torch.manual_seed(n)
        h.m.finish(Bidding(dealer), hands, {s: h.Player(name) if s == 0 else net for s in range(4)}, log)
        said[name] = [x[2] for x in log if x[1] == 0]
        kinds[name].update(expert_bot.bid_action_to_dict(x)["action"] if not isinstance(x, tuple) else "saut" for x in said[name])
        # La vraie main n'est jamais ecartee par ses propres annonces, habitude connue ou non.
        assert h.Player(name).fits(0, [hands[0]], log) == [[1.0]] and max(h.Player(*h.NAMES).fits(0, [hands[0]], log)[0]) == 1.0
        differ[name] += said[name] != said["reference"]
print("donnes ou l'habitude change une annonce :", dict(differ))
assert all(differ[n] for n in h.NAMES if n != "reference") and all(getattr(expert_bot, k) is v or getattr(expert_bot, k) == v for k, v in defaults.items())
ref = kinds["reference"]
assert kinds["propose leger"]["propose"] > ref["propose"] > kinds["propose peu"]["propose"]
assert kinds["emballe facilement"]["emballer"] > ref["emballer"] > kinds["emballe rarement"]["emballer"]
assert kinds["part seul trop tot"]["propose"] > ref["propose"] and kinds["part seul trop tot"]["solo"] >= ref["solo"] and kinds["miseres souvent"]["misere"] > ref["misere"]

# Aucune habitude a deviner : savoir et ignorer donnent le meme choix.
names, h.NAMES, h.BLOCK = h.NAMES, ("reference",), 6
assert all(r[2] == r[3] == 0.0 and r[4] == r[5] and r[6] is None for r in h.block(1))
h.NAMES = names

# Choix differents forces (sait : la premiere autre annonce ; ignore : rien) : la comparaison passe par les mains neuves et la vraie donne.
normal, turn = h.pick, [0]


def forced(gains, different):
    turn[0] += 1
    return next(iter(gains)) if turn[0] % 2 else None


h.pick, h.BLOCK = forced, 5
split = [r for r in h.block(3) if r[6] is not None]
assert split and all(r[3] == r[4] - r[5] for r in split) and any(r[2] != 0.0 for r in split) and any(r[4] != 0.0 for r in split), split
h.pick, h.BLOCK = normal, 9

start, rows = time.time(), h.block(2)
print("%.2f s par donne (60 mains, 8 mondes)" % ((time.time() - start) / len(rows)))
assert len(rows) == h.BLOCK and {r[1] for r in rows} == set(names)
h.report(rows + [(x[0] + 1, *x[1:]) for x in rows])


def fake(gain, real=0.2):
    return [(s, n, gain[n] + 0.01 * (s % 2), real, real + 0.1 * (s % 3), 0.0, None) for s in range(40) for n in names]


low = dict.fromkeys(names, 0.0)
assert h.verdict(fake(low)) == ("ARRET", []) and h.verdict(fake({**low, "monte trop": 0.2})) == ("SUITE", ["monte trop"])
assert h.verdict(fake(low, -0.2))[0].startswith("NON CONCLUANT") and h.verdict(fake(dict.fromkeys(names, 0.045)))[0] != "SUITE"
print("OK")
