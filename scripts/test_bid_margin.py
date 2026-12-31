"""Verifie scripts/bid_margin.py (moins d'une minute). Usage : python scripts/test_bid_margin.py [dossier des poids]"""

import collections
import random
import sys
import time

sys.path.insert(0, ".")

import torch

from engine.bidding import Bidding
from scripts import bid_margin as m
from scripts import train_free_bid
from scripts.expert_bid_ab import load_game_ai
from scripts.train_free_bid import auction, deals, load, next_pack, same_auction, warm_net

load_game_ai(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1][0] != "-" else "godot_weights_ingame")
train_free_bid.CURRENT_BOTS = "--current-bots" in sys.argv
torch.set_grad_enabled(False)
torch.set_num_threads(1)
assert abs(m.uniform_shape((2, 3, 4, 4)) - 0.2155) < 1e-3 and abs(m.uniform_shape((1, 3, 4, 5)) - 0.1293) < 1e-3

net = load(warm_net().state_dict())
m.STATE.update(net=net, tries=60, keep=8, shapes=collections.defaultdict(lambda: 1.0))
clock = collections.Counter()
source = deals(random.Random(5))
item, n, decisions = next(source), 0, 0
while n < 12:
    hands, dealer, trou = item
    nets = {0: net} if n % 2 else {s: net for s in range(4)}
    torch.manual_seed(n)
    ref = auction(nets, hands, dealer, trou)
    if trou is None:
        # Meme enchere que auction() a hasard egal ; rejouer l'annonce tiree depuis une photo ne modifie pas la photo.
        torch.manual_seed(n)
        log = []
        b = m.finish(Bidding(dealer), hands, nets, log)
        assert same_auction(b, ref)
        for i, x in enumerate(log):
            if x[1] != 0:
                continue
            photo = repr(vars(x[0]))
            start = time.time()
            worlds, ess, exact = m.imagine(hands[0], 0, log[:i], nets, random.Random(n), 60, 8)
            clock["mains"] += time.time() - start
            assert all(w[0] == hands[0] and sorted(sum(w, [])) == list(range(52)) for w in worlds) and 1 <= ess <= 16.001 and len(worlds) == 8
            # La vraie donne n'est jamais ecartee par ses propres annonces : poids plein cote bots.
            assert all(m.likelihoods(s, [hands[s]], log[:i], nets)[1] == [True] for s in (1, 2, 3))
            start = time.time()
            step = m.study(x, log[:i], hands, dealer, nets, b, m.points(b, hands, dealer)[0][0], 3, random.Random(n))
            clock["tout"] += time.time() - start
            assert photo == repr(vars(x[0])), "photo modifiee"
            assert step is None or all(a[0] != step["tiree"] for a in step["notees"])
            decisions += 1
        n += 1
    item = source.send(next_pack(ref, m.points(ref, hands, dealer)[1], dealer))

assert collections.Counter(m.systematic([1, 0, 3], 8, random.Random(1))) == {0: 2, 2: 6}

# Regle : premiere decision qui passe le seuil ; T0 : seulement si une annonce notee est plus probable que celle tiree.
row = {"etapes": [{"p": 0.6, "notees": [(1, 0.3, 1.0, 1.0, -7.0)]}, {"p": 0.2, "notees": [(2, 0.7, 4.0, 1.0, 5.0), (3, 0.1, 9.0, 9.0, 1.0)]}]}
assert m.first_change(row, m.search_rule(0.5))[4] == -7.0
assert m.first_change(row, m.search_rule(3.0)) is None  # la meilleure simulee (9 +-9) ne passe pas
assert m.first_change(row, m.likeliest)[4] == 5.0
print("OK (%d decisions ; par decision : mains %.3f s, tout %.3f s)" % (decisions, clock["mains"] / decisions, clock["tout"] / decisions))
