"""Verifie scripts/after_corrector.py. Usage : python scripts/test_after_corrector.py [dossier des poids] [correcteur.pt]"""

import collections
import random
import sys

sys.path.insert(0, ".")

import torch

from agents import card_corrector as cc
from agents import expert_bot, rollouts
from scripts import after_corrector as t
from scripts import card_blunders as cb
from scripts import train_card
from scripts.train import declarer_role_and_seats

torch.manual_seed(1)
fake = {r: {"net": cc.new_net().eval(), "seuil": 0.0} for r in ("solo:decl", "misere_etalee:def")}  # hasard : corrige souvent
parts = cc.load(sys.argv[2]) if len(sys.argv) > 2 else fake
t.setup(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame", parts, None, float("inf"))
t.m.STATE["shapes"] = collections.defaultdict(lambda: 1.0)

# 1. Decalage : seules ces annonces bougent, l'original reste intact.
x = torch.rand(2, t.STATE["net"].trunk[0].in_features)
gap = t.STATE["variants"]["etalee -2"](x)[0] - t.STATE["net"](x)[0]
assert torch.allclose(gap[:, t.ETALEE], torch.tensor(-2.0), atol=1e-4) and gap.abs().sum(1).allclose(torch.tensor(2.0), atol=1e-3)

found, seed = collections.defaultdict(list), 0
while min(len(found[k]) for k in ("solo", "misere_etalee", "misere_grande")) < 3:
    seed += 1
    for d in train_card.contracts(seed, 50):
        found[cb.role_name(d[3].locked_contract)].append(d)

changed = 0
for kind, camp in (("solo", "decl"), ("misere_etalee", "def")):
    for _, hands, dealer, b, log, nets in found[kind][:3]:
        contract = b.locked_contract
        decl = declarer_role_and_seats(contract)[1]
        mine = [s for s in range(4) if (s in decl) == (camp == "decl")]
        # 2. Une donne : memes points que le duel de train_card, sans et avec correcteur.
        for p in ({}, parts):
            pts = t.play(b, hands, dealer, p)[0]
            assert abs(sum(pts[s] for s in mine) / len(mine) - train_card.play(hands, dealer, b, camp, p.get(kind + ":" + camp))[0]) < 1e-9
        # 3. Suites v2 en lot : exactement la donne jouee carte par carte.
        for p in (parts, fake):
            one = t.play(b, hands, dealer, p)[1]
            g = t.dispatch_play_phase2(contract, [list(h) for h in hands], dealer, b.bid_summary, True)
            g2 = rollouts.clone_with_hands(g, g.hands)
            t.finish_corrected([g, g2], contract, p)
            assert g.play_log == g2.play_log == one.play_log
            changed += one.play_log != t.play(b, hands, dealer, {})[1].play_log
        # 4. Siege laisse a l'humain : jamais corrige.
        real, asked = cc.correct, set()
        cc.correct = lambda part, game, seat, base: asked.add(seat) or base
        t.play(b, hands, dealer, parts, skip=mine[0])
        cc.correct = real
        assert mine[0] not in asked and len(asked) == 3
assert changed

# 5. Defense ExpertBot : la defense seulement.
for _, hands, dealer, b, _, _ in found["misere_grande"][:3]:
    decl = declarer_role_and_seats(b.locked_contract)[1]
    real, asked = expert_bot.choose_card, set()
    expert_bot.choose_card = lambda g, s: asked.add(s) or real(g, s)
    t.play(b, hands, dealer, {}, expert_def=True)
    expert_bot.choose_card = real
    assert asked == {s for s in range(4) if s not in decl}

# 6. Blocs entiers, et gain nul d'une variante identique.
t.STATE["variants"]["identique"] = t.shifted(t.STATE["net"], t.ETALEE, 0.0)
rows = t.bids_block(5) + t.bids_block(6)
assert rows and not any("identique" in r["gains"] for r in rows) and any(r["gains"] for r in rows)
assert all(len(r["points"]) == len(r["reussite"]) == 3 for r in rows)
assert all(r["apres"]["identique"] == r["contrat"] for r in rows)
t.report("bids", rows)
t.report("defence", t.defence_block(7))
real = t.declarer_role_and_seats
t.declarer_role_and_seats = lambda c: (real(c)[0], [0, 1, 2, 3])  # quatre declarants : aucune defense a noter
rows = t.defence_block(7)
t.declarer_role_and_seats = real
assert any(r["contrat"] in t.DEFENCES for r in rows) and not any("gain" in r for r in rows)
t.report("defence", rows)
train_card.KEEP, train_card.TRIES, t.JUDGE_KEEP, t.JUDGE_TRIES = 2, 8, 3, 9
rows = []
while not rows:
    seed += 1
    rows = t.suites_block(seed)
t.report("suites", rows)

# 7. Grande : seules grande et petite changent, le siege humain garde sa defense, l'IA n'annonce plus l'etalee.
d = found["misere_grande"][0]
decl = declarer_role_and_seats(d[3].locked_contract)[1]
away = [s for s in range(4) if s not in decl]
real, asked = expert_bot.choose_card, set()
expert_bot.choose_card = lambda g, s: asked.add(s) or real(g, s)
t.play(d[3], d[1], d[2], {}, skip=away[0], expert_def=True)
expert_bot.choose_card = real
assert asked == set(away[1:])
t.setup(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame", parts, None, float("inf"), grande=True)
rows = [r for s in range(8, 14) for r in t.bids_block(s)]
assert all(len(set(r["points"])) == 1 for r in rows if r["contrat"].rsplit(":", 1)[0] not in t.EXPERT_KINDS)
assert any(len(set(r["points"])) > 1 for r in rows) and set(rows[0]["apres"]) == set(t.GRANDE_VARIANTS)
assert any("bots" in r for r in rows) and all(r["table"] == "bots" and len(r["bots"]) == 3 for r in rows if "bots" in r)
t.report("grande", rows)
print("OK")
