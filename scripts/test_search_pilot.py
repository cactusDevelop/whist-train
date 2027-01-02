"""Verifie scripts/search_pilot.py (environ une minute). Usage : python scripts/test_search_pilot.py [dossier des poids]"""

import collections
import copy
import json
import random
import sys

sys.path.insert(0, ".")

import torch

from agents import card_corrector as cc
from scripts import after_corrector, raise_on_top_ab
from scripts import bid_margin as m
from scripts import search_pilot as s
from scripts import train_free_bid
from scripts.expert_bid_ab import load_game_ai
from scripts.train_free_bid import load, warm_net

load_game_ai(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1][0] != "-" else "godot_weights_ingame")
train_free_bid.CURRENT_BOTS = "--current-bots" in sys.argv
torch.set_grad_enabled(False)
torch.set_num_threads(1)
net = load(warm_net().state_dict())
m.BLOCK = 12
m.STATE.update(net=net, tries=16, keep=4, shapes=collections.defaultdict(lambda: 1.0))
s.STATE.update(net=net, epochs=s.EPOCHS)

# Le rejeu sans simulation retrouve les memes decisions, et refuse des lignes modifiees.
blocks = []
for table, seed in (("bots", 11), ("bots", 12), ("IA", 13)):
    m.STATE["table"] = table
    rows = json.loads(json.dumps(m.block(seed)))
    got = s.replay_block((seed, table, rows))
    assert got is not None and len(got[1]) == sum(len(r["etapes"]) for r in rows)
    blocks.append(((table, seed), *got))
    wrong = copy.deepcopy(rows)
    next(r for r in wrong if r["etapes"])["etapes"][0]["p"] += 0.01
    assert s.replay_block((seed, table, wrong)) is None

# Carte du jeu actuel : le rejeu retombe sur les memes donnes ; le siege laisse a l'humain n'est jamais celui de l'IA.
real_load, real_play, humans = cc.load, after_corrector.play, []
cc.load = lambda path: {r: {"net": cc.new_net().eval(), "seuil": 0.0} for r in ("solo:decl", "misere_etalee:def")}
after_corrector.play = lambda b, h, d, parts, skip, expert_def: humans.append((skip, expert_def)) or real_play(b, h, d, parts, skip, expert_def)
after_corrector.use_current_cards("", ("misere_grande",))
m.STATE["table"] = "IA"
rows = json.loads(json.dumps(m.block(14)))
assert s.replay_block((14, "IA", rows)) is not None and humans and all(x[0] in range(4) for x in humans)
raise_on_top_ab.CARDS = lambda b, h, d, human: ([human] * 4, None)
b = after_corrector.auction({}, *next(s.deals(random.Random(1))))
assert b.general_pass or all(raise_on_top_ab.points(b, [[c] for c in range(4)], 0, x)[0][0] != x for x in range(4))
raise_on_top_ab.CARDS, cc.load, after_corrector.play = None, real_load, real_play

d = s.STATE["data"] = s.tensors(blocks, net)
n = len(d["run"])
assert (d["logp"].exp().gather(1, d["action"].unsqueeze(1)) > 0).all() and d["mask"].gather(1, d["action"].unsqueeze(1)).all()
rows = torch.arange(n)

# Reseau inchange : aucun gain, aucun changement. Reseau qui prend toujours les corrections nettes : le gain de la mesure 3.
value, changed, _ = s.one_change(d, rows, d["logp"])
assert abs(changed) < 1e-6 and all(abs(v) < 1e-6 for v in value.values())
d["target"][0] = int(d["noted"][0].float().argmax())  # au moins une correction, meme si la petite simulation n'en trouve pas
sure = torch.full_like(d["logp"], -1e9)
sure[rows, torch.where(d["target"] >= 0, d["target"], d["action"])] = 0.0
value, changed, unseen = s.one_change(d, rows, sure)
expected = {}
for i in range(n):
    if d["target"][i] >= 0:
        expected.setdefault(d["deal"][i], float(d["real"][i, d["target"][i]]))
assert abs(changed - len(expected)) < 1e-6 and abs(unseen) < 1e-6
assert all(abs(value[k] - v) < 1e-4 for k, v in expected.items())

# L'apprentissage baisse sa perte et ne touche pas l'original.
before = {k: v.clone() for k, v in net.state_dict().items()}
for mode, strength in (("nettes", 1.0), ("notes", 10.0)):
    (_, new), = s.learn(d, rows, mode, strength, (30,), 1)
    assert s.loss_of(new, d, rows, mode, strength) < s.loss_of(net, d, rows, mode, strength)
assert all(torch.equal(v, net.state_dict()[k]) for k, v in before.items())
assert len(s.fold(([("IA", 13)], "nettes", 1.0))) == len(s.EPOCHS)

# Correction des notes : retrouve une pente par annonce et un biais, ignore les lignes tenues a part, laisse a 0 les notes sans erreur type.
g = torch.Generator().manual_seed(1)
k = 40000
action, table, se = torch.randint(0, 3, (k,), generator=g), torch.randint(0, 2, (k,), generator=g), torch.full((k,), 2.5)
note = 8 * torch.randn(k, generator=g)
true = torch.tensor([0.3, 0.6, 0.9])[action] * note + torch.tensor([0.0, 2.0, -2.0])[action]
real, fit = true + 5 * torch.randn(k, generator=g), torch.arange(k) < 30000
se[-1] = 0.0
got = s.calibrated(table, action, note, se, real, fit)
assert (got - true)[:-1].abs().mean() < 0.4 < (note - true).abs().mean() and got[-1] == 0
real[~fit] = 1e6
assert torch.equal(got, s.calibrated(table, action, note, se, real, fit))
fixed = s.corrected(d, rows)
assert (fixed[~d["noted"]] == 0).all() and not torch.equal(fixed, d["note"])
(_, new), = s.learn(d, rows, "etalon", 0.25, (5,), 1)
assert not torch.equal(s.log_policy(new, d["obs"], d["mask"]), d["logp"])

# Donnes neuves : une copie identique ne change rien.
s.FRESH_BLOCK = 15
s.STATE["new"] = net
assert all(v == 0.0 and not diff for _, _, v, diff in s.fresh_block(5))
s.STATE["new"] = new
assert len(s.fresh_block(5)) == 30
print("OK (%d decisions)" % n)
