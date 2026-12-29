"""Verifie scripts/human_partner.py (moins d'une minute). Usage : python scripts/test_human_partner.py [dossier des poids]"""

import sys

sys.path.insert(0, ".")

import torch

from scripts import free_bid_table as f
from scripts import human_partner as h
from scripts.expert_bid_ab import load_game_ai
from scripts.train_free_bid import warm_net

load_game_ai(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame")
torch.set_grad_enabled(False)
net = warm_net().eval()
f.STATE.update({"telle quelle": f.Player(net, 1.0), "arms": h.ARMS})

# Bras bots et IA : exactement ceux de free_bid_table, donnes et points.
seed = h.SEED + 599_000_000
f.BLOCK = h.BLOCK = 25
mine, ref = h.block(seed), f.human_block(seed)
assert len(mine) == len(ref) == 75
for (p, s, seat, arms), (p2, s2, seat2, arms2, _) in zip(mine, ref):
    assert (p, s, seat) == (p2, s2, seat2)
    for arm in ("bots", "IA"):
        for k in ("pts", "contrat", "decl", "ok", "propose", "role"):
            assert arms[arm][k] == arms2[arm][k], (p, arm, k)

# Invariants des bras, sur l'IA de depart (poids du bot imite).
rows = [r for x in range(8) for r in h.block(seed + 1 + x)]
for profile, _, seat, arms in rows:
    for arm in h.ARMS:
        x = arms[arm]
        assert abs(sum(x["pts"])) < 1e-6
        assert bool(x["role"]) == bool(x["auteur"][0])
    if arms["bots plafond 9"]["role"]:
        x = arms["bots plafond 9"]
        assert x["auteur"][0] != "humain" or x["auteur"][1] != "montee" or int(x["contrat"].split("-")[1]) <= 9, x
raised = [a["auteur"] for r in rows for a in r[3].values() if a["role"]]
assert raised and {x[0] for x in raised} <= {"humain", "partenaire"}, set(raised)
assert any(r[3]["partenaire bot"]["pts"] != r[3]["IA"]["pts"] for r in rows)

# Derniere annonce utile des deux partenaires : passe et passe parole ne fixent pas le niveau.
from agents import expert_bot
from engine.bidding import ACTION_PASS, ACTION_PASS_PAROLE, ACTION_RAISE

pack = {"declarer": 0, "partner": 2}
assert h.author([(2, ACTION_RAISE, None), (2, ACTION_PASS_PAROLE, None), (0, (expert_bot.RAISE_TO, 11), None), (0, ACTION_PASS, None)], pack, 0) == ("humain", "montee", "rien")
assert h.author([(0, ACTION_RAISE, None), (2, ACTION_RAISE, None), (1, ACTION_RAISE, None)], pack, 0)[0] == "partenaire"
h.report(rows)

# Detail : bras communs identiques ; une seule des deux corrections suffit quand l'autre n'a rien change.
h.STATE["arms"] = h.DETAIL
more = [r for x in range(3) for r in h.block(seed + 1 + x)]
for a, b in zip(more, rows):
    for arm in ("bots", "IA", "partenaire bot", "bots plafond 9"):
        assert a[3][arm] == b[3][arm], arm
assert any(r[3]["entree bot"]["pts"] != r[3]["IA"]["pts"] for r in more)
h.report(more)

# Montee libre : bras de base inchanges, l'humain monte parfois d'un cran et parfois saute, jamais une annonce illegale (auction leve).
h.STATE["arms"] = h.LIBRE
free = [r for x in range(8) for r in h.block(seed + 1 + x)]
for a, b in zip(free, rows):
    for arm in ("bots", "IA"):
        assert a[3][arm] == b[3][arm], arm
assert any(r[3]["bots" + h.FREE]["pts"] != r[3]["bots"]["pts"] for r in free)
assert any(r[3]["bots" + h.FREE]["auteur"][:2] == ("humain", "montee") for r in free)
h.report(free)
print("OK")
