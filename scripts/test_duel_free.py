"""Verifie scripts/duel_free.py (moins d'une minute). Usage : python scripts/test_duel_free.py [dossier des poids]"""

import sys

sys.path.insert(0, ".")

import torch

from scripts import duel_free as d
from scripts import search_pilot as s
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
print("OK")
