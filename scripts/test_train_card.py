"""Verifie scripts/train_card.py (notes, duel) et agents/card_corrector.py ; apprentissage : scripts/test_card_fit.py. Usage : python scripts/test_train_card.py [dossier des poids]"""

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
from engine.cards import NUM_CARDS, NUM_PLAYERS
from engine.observation import BID_SEAT_DIM, OBS_DIM, _OFF
from scripts import ai_insights
from scripts import card_blunders as cb
from scripts import train_card as t
from scripts import train_free_bid
from scripts.expert_bid_ab import load_game_ai
from scripts.train import declarer_role_and_seats, dispatch_play_phase2, real_points_by_seat

WEIGHTS = sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame"
load_game_ai(WEIGHTS)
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

    # Duel contre un ancien correcteur : ecart nul contre lui-meme, pas contre la carte du jeu.
    torch.manual_seed(3)
    parts = {"solo:decl": {"net": cc.new_net().eval(), "seuil": 0.0}}
    t.STATE.update(correcteur=parts, ancien=parts)
    itself = [r for s in range(3) for r in t.duel_block(s)]
    t.STATE["ancien"] = {}
    alone = [r for s in range(3) for r in t.duel_block(s)]
    assert itself and len(itself) == len(alone) and not any(r[2] for r in itself) and any(r[2] for r in alone)

    # Partenaire au hasard : jamais corrige, et le meme d'un bras a l'autre.
    camp, _, hands, dealer, b, _, _ = samples["emballage:decl"][0]
    c = b.locked_contract
    real_correct, asked = cc.correct, set()
    cc.correct = lambda part, game, seat, base: asked.add(seat) or base
    first = t.play(hands, dealer, b, camp, None, (c["partner"], 7))
    assert first == t.play(hands, dealer, b, camp, {}, (c["partner"], 7)) and asked == {c["declarer"]}, asked
    cc.correct = real_correct

    # Couleurs : l'entree permutee est celle de la donne permutee (sauf le rang max des annonces, approche assumee).
    fixed = np.ones(OBS_DIM, bool)
    for r in range(NUM_PLAYERS):
        fixed[_OFF["Ls"] + r * BID_SEAT_DIM + 8:_OFF["Ls"] + (r + 1) * BID_SEAT_DIM - 4] = False
    perm = (2, 0, 3, 1)
    move = lambda card: perm[card // 13] * 13 + card % 13
    index, cards = t.recolour(perm)
    for role in t.ROLES:
        _, _, hands, dealer, b, _, _ = samples[role][0]
        contract = b.locked_contract
        other = {k: perm[v] if k in ("suit", "trump") and v is not None else v for k, v in contract.items()}
        summary = [{k: [v[perm.index(s)] for s in range(4)] if k in ("proposed", "emballed") else v for k, v in e.items()} for e in b.bid_summary]
        one = dispatch_play_phase2(contract, [list(h) for h in hands], dealer, b.bid_summary, True)
        two = dispatch_play_phase2(other, [sorted(map(move, h)) for h in hands], dealer, summary, True)
        while not one.done:
            legal = [x for x, ok in enumerate(one.legal_action_mask(one.turn)) if ok]
            card = rng.choice(legal)
            x, y = cc.inputs(one, one.turn, card), cc.inputs(two, two.turn, move(card))
            assert np.array_equal(x[index.numpy()][:OBS_DIM][fixed], y[:OBS_DIM][fixed]) and np.array_equal(x[index.numpy()][OBS_DIM:], y[OBS_DIM:]), role
            assert np.array_equal(np.asarray(one.legal_action_mask(one.turn))[cards.numpy()], np.asarray(two.legal_action_mask(two.turn)))
            one.step(one.turn, card), two.step(two.turn, move(card))

# Depart chaud : memes couches cachees que le reseau existant, aucune correction.
for role in t.ROLES:
    old = ai_insights.load_role(WEIGHTS, t.WARM[role], OBS_DIM)
    x = torch.rand(3, cc.INPUT_DIM)
    new = t.start_net(old)
    assert torch.allclose(new.trunk(x), old.trunk(x[:, :OBS_DIM]), atol=1e-5) and not new(x)[0].any()

# 4. Notes enregistrees puis relues a l'identique.
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "n.npz")
    t.save([{"role": 0, "donne": 3, **row}] * 2, path)
    with np.load(path) as back:
        assert np.array_equal(back["gain"][1], row["gain"]) and np.array_equal(back["x"][0], row["x"]) and back["donne"][0] == 3
print("OK")
