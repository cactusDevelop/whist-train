"""Verifie scripts/train_card.py et agents/card_corrector.py. Usage : python scripts/test_train_card.py [dossier des poids]"""

import collections
import os
import random
import sys
import tempfile

sys.path.insert(0, ".")

import numpy as np
import torch

from agents import card_corrector as cc
from agents import rollouts
from engine.cards import NUM_CARDS
from scripts import card_blunders as cb
from scripts import train_card as t
from scripts import train_free_bid
from scripts.expert_bid_ab import load_game_ai
from scripts.train import declarer_role_and_seats, real_points_by_seat

load_game_ai(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame")
train_free_bid.CURRENT_BOTS = True
t.m.STATE["shapes"] = collections.defaultdict(lambda: 1.0)
t.STATE.update(net=train_free_bid.warm_net().eval(), fin=float("inf"))
t.KEEP, t.TRIES = 2, 8
rng = random.Random(1)

# Donnes reelles des trois roles ; l'etalee vient d'une enchere imposee par sa rarete.
samples, seed = collections.defaultdict(list), 0
with torch.no_grad():
    while min(len(samples[r]) for r in t.ROLES) < 4:
        seed += 1
        for deal in t.contracts(seed, 50):
            for camp in ("decl", "def"):
                role = cb.role_name(deal[3].locked_contract) + ":" + camp
                if role in t.ROLES and len(samples[role]) < 4:
                    samples[role].append((camp,) + deal)

    real_worlds, kinds = cb.worlds, collections.Counter()
    for role in t.ROLES:
        for camp, _, hands, dealer, b, log, nets in samples[role]:
            contract = b.locked_contract
            kind, decl = declarer_role_and_seats(contract)
            _, spots = cb.play_through(hands, dealer, b, camp, rng)
            pool = [x for g in spots.values() for x in g]
            assert pool and all((seat in decl) == (camp == "decl") for _, seat in pool), role
            for spot, seat in rng.sample(pool, min(3, len(pool))):
                kinds["1er pli"] += spot.trick_count == 0
                kinds["fournit"] += bool(spot.current_trick) and any(c // 13 == spot.current_trick[0][1] // 13 for c in spot.hands[seat])
                # 1. Notes : si les mains imaginees sont les vraies, la note est l'ecart de VRAIS points de ce siege, signe compris.
                cb.worlds = lambda g, *args: ([g.hands] * 2, 2.0)
                real_slips, cb.slips = cb.slips, lambda games, n, r: rollouts.play_out_expert(games)
                row = t.grade(spot, seat, contract, decl, camp, log, nets, rng)
                cb.worlds, cb.slips = real_worlds, real_slips
                base = cb.game_card(spot, contract)
                assert row["base"] == base and row["gain"][base] == 0
                assert np.flatnonzero(row["mask"]).tolist() == [c for c, ok in enumerate(spot.legal_action_mask(seat)) if ok]

                def real(card):
                    ends = []
                    for finish in (lambda g: cb.finish_game([g], contract), lambda g: rollouts.play_out_expert([g])):
                        g = rollouts.clone_with_hands(spot, spot.hands)
                        g.step(seat, card)
                        finish(g)
                        ends.append(real_points_by_seat(kind, g, contract)[seat])
                    return sum(ends) / 2

                for c in np.flatnonzero(row["mask"]):
                    assert abs(row["gain"][c] - (real(int(c)) - real(base))) < 1e-4, (role, c, row["gain"][c])
                    kinds["ecart"] += row["gain"][c] != 0
                # 2. Le correcteur : rien sans gain prevu, sinon la carte prevue, jamais une carte interdite.
                net = cc.new_net()
                for p in net.parameters():
                    p.zero_()
                part = {"net": net, "seuil": 1.0}
                assert cc.correct(part, spot, seat, base) == base == cc.correct(None, spot, seat, base)
                other = next(int(c) for c in np.flatnonzero(row["mask"]) if c != base)
                net.policy_head.bias[other] = 2.0 / cc.SCALE
                net.policy_head.bias[[c for c in range(NUM_CARDS) if not row["mask"][c]]] = 9.0
                assert cc.correct(part, spot, seat, base) == other
                part["seuil"] = 3.0
                assert cc.correct(part, spot, seat, base) == base
    assert kinds["1er pli"] and kinds["fournit"] and kinds["ecart"] > 20, kinds

    # 3. Sans correction, le duel rejoue exactement la meme donne.
    for role in t.ROLES:
        camp, _, hands, dealer, b, _, _ = samples[role][0]
        assert t.play(hands, dealer, b, camp, None) == t.play(hands, dealer, b, camp, {"net": net, "seuil": float("inf")})


# 4. Apprentissage : un gain qui depend de l'observation est trouve ; un pur bruit ne change rien de bon ni de mauvais.
def fake(signal, n=6000):
    r = np.random.default_rng(1)
    d = {"x": np.zeros((n, cc.INPUT_DIM), np.float16), "mask": np.zeros((n, NUM_CARDS), bool), "base": np.zeros(n, np.int64),
         "ess": np.full(n, 40.0), "donne": np.arange(n) // 2}
    d["mask"][:, :5] = True
    d["x"][:, :20] = r.integers(0, 2, (n, 20))
    d["x"][:, cc.OBS_DIM] = 1
    d["gain"] = np.where(d["mask"], r.normal(0, 3, (n, NUM_CARDS)), 0).astype(np.float32)
    d["gain"][:, 3] += np.where(d["x"][:, 7] == 1, 4, -4) * signal
    d["gain"][:, 0] = 0
    d["reussite"] = d["gain"] / 100
    return d


_, threshold, good = t.fit_role(fake(1), epochs=30)
assert threshold is not None and good["points"][0] > 1.5 and 0.35 < good["change"] < 0.65, good
_, threshold, bad = t.fit_role(fake(0), epochs=30)
assert threshold is None or abs(bad["points"][0]) < 3 * bad["points"][1] + 0.05, bad

# 5. Notes enregistrees puis relues a l'identique.
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "n.npz")
    t.save([{"role": 0, "donne": 3, **row}] * 2, path)
    with np.load(path) as back:
        assert np.array_equal(back["gain"][1], row["gain"]) and np.array_equal(back["x"][0], row["x"]) and back["donne"][0] == 3
print("OK")
