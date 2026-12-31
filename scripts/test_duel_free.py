"""Verifie scripts/duel_free.py (moins d'une minute). Usage : python scripts/test_duel_free.py [dossier des poids]"""

import random
import sys

sys.path.insert(0, ".")

import torch

from agents import expert_bot
from engine.bidding import ACTION_PASS_PAROLE, Bidding
from engine.trou import detect_trou
from engine.whisted import deal_whisted
from scripts import duel_free as d
from scripts import search_pilot as s
from scripts import train_free_bid as t
from scripts.expert_bid_ab import load_game_ai
from scripts.train_free_bid import load, warm_net

load_game_ai(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame")
torch.set_grad_enabled(False)
torch.set_num_threads(1)
s.FRESH_BLOCK = 30
old = load(warm_net().state_dict())
s.STATE.update(net=old, new=load(old.state_dict()))
same = d.human_block(1)
assert len(same) == 60 and all(x[2] == x[3] for x in same)  # meme reseau : aucune difference

torch.manual_seed(0)
s.STATE["new"] = load({k: v + 0.1 * torch.randn_like(v) if k.startswith("policy") else v for k, v in old.state_dict().items()})
rows = d.human_block(1)
assert [x[2] for x in rows] == [x[2] for x in same]  # le bras des anciennes ne depend pas de la nouvelle
assert any(x[2] != x[3] for x in rows)
for x in rows:
    for pts, where, ok in x[2:]:
        assert (where == 4) == (pts == 0.0 and where == 4) and (not ok or where == 0)
d.report(s.fresh_block(2) + s.fresh_block(3), rows + d.human_block(2))
# bots actuels : 4 bots annoncent exactement comme expert_bot.apply_bid, et le passe parole sert
rng, parole = random.Random(5), 0
for table in (False, True):
    t.CURRENT_BOTS = table
    diff = 0
    for i in range(400):
        rng.seed(i)
        hands, dealer = deal_whisted(None, i % 4, rng), i % 4
        if detect_trou(hands) is not None:
            continue
        log, b = [], Bidding(dealer)
        t.auction({}, hands, dealer, None, trace=log)
        ref = []
        while not b.finished:
            seat = b.turn
            ref.append((seat, expert_bot.apply_bid(b, seat, hands[seat])))
        diff += [x[:2] for x in log] != ref
        parole += table and any(x[1] == ACTION_PASS_PAROLE for x in ref)
    assert (diff == 0) == table, (table, diff)
assert parole
t.CURRENT_BOTS = False
print("OK")
