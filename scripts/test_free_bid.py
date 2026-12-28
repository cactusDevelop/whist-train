"""Verifie scripts/train_free_bid.py (moins d'une minute). Usage : python scripts/test_free_bid.py [dossier des poids]"""

import copy
import random
import sys

sys.path.insert(0, ".")

import torch

from agents import bid_ppo, expert_bot
from scripts import train_free_bid as t
from scripts.expert_bid_ab import load_game_ai

load_game_ai(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame")
net, rng = t.warm_net().eval(), random.Random(2)

# Avantages : identiques au calcul de reference, siege par siege.
steps = [[(None, None, 0, None, v) for v in vs] for vs in ((0.3, -1.0, 0.5), (2.0,), (0.1, 0.2))]
buf = bid_ppo.new_buffer()
for seat, pts in zip(steps, (12.0, -7.0, 3.0)):
    bid_ppo.record_seat(buf, [s + (None, 0.0) for s in seat], pts)
flat = [s[4] * bid_ppo.RETURN_SCALE for seat in steps for s in seat]
got = t.advantages(buf["ret"], [False, False, True, True, False, True], flat)
assert all(abs(x - y) < 1e-9 for x, y in zip(got, buf["adv"])), (got, buf["adv"])

forced_n = same = 0
source = t.deals(rng)
for _ in range(700):
    hands, dealer, trou = next(source)
    # Depart chaud : memes sorties que le reseau du jeu, malgre les colonnes ajoutees.
    b = t.Bidding(dealer)
    obs = torch.tensor(t.full_observation(b, b.turn, hands[b.turn]))
    old = t.game_ai.BIDDER.net(obs[:-t.EXTRA_DIM].unsqueeze(0))[0]
    assert torch.allclose(net(obs.unsqueeze(0))[0], old, atol=1e-4)
    # La politique ne depend pas des mains cachees : memes entrees si on echange deux autres mains.
    seat = b.turn
    x, y = (seat + 1) % 4, (seat + 2) % 4
    swapped = list(hands)
    swapped[x], swapped[y] = hands[y], hands[x]
    assert t.full_observation(b, seat, swapped[seat]) == obs.tolist() or torch.allclose(
        torch.tensor(t.full_observation(b, seat, swapped[seat])), obs)
    assert not torch.equal(t.all_hands(hands, seat), t.all_hands(swapped, seat)) and t.all_hands(hands, seat).sum() == 52
    # Bluff force : memes tirages, donc jamais illegal (plantage du 27/12).
    others, bluffs, draw = {s: net for s in range(4) if s != seat}, {}, rng.randrange(2 ** 31)
    torch.manual_seed(draw)
    t.auction(others, hands, dealer, trou, bluffs=bluffs)
    if seat in bluffs:
        torch.manual_seed(draw)
        t.auction(others, hands, dealer, trou, forced=(seat, bluffs[seat][0]))
        forced_n += 1
    # Encheres identiques => memes points (raccourci du bilan).
    if same < 15:
        r1, r2 = t.auction({}, hands, dealer, trou), t.auction({}, hands, dealer, trou)
        assert t.same_auction(r1, r2)
        assert t.points(r1, hands, dealer)[0] == t.points(r2, hands, dealer)[0]
        same += 1
assert forced_n >= 3, forced_n

# Annonces offertes (whist-4-it) : annonces au hasard, tout ce que le masque permet est applicable et depasse le contrat en tete.
jumps = 0
for _ in range(1500):
    hands, dealer, trou = next(source)
    b = t.Bidding(dealer)
    if trou is not None:
        b.seed_trou(trou, (trou["declarer"], trou["partner"]))
    while not b.finished:
        seat, mask = b.turn, t.legal_mask(b, b.turn, hands[b.turn])
        assert mask.any()
        choices = [t.to_apply(b, seat, a) for a in mask.nonzero().flatten().tolist()]
        for c in choices:
            trial = copy.deepcopy(b) if isinstance(c, tuple) or rng.random() < 0.05 else None
            if trial is not None and not (c == t.ACTION_PASS and b.can_keep_trou(seat)):
                assert expert_bot.apply_choice(trial, seat, c), c
                jumps += isinstance(c, tuple)
                top = t.top_contract(trial)
                if c not in (0, t.ACTION_PASS) and trial.lie_contract_index[seat] != -1 and not trial.contracts[
                        trial.lie_contract_index[seat]].get("parole_pending"):
                    assert trial._score(trial.contracts[trial.lie_contract_index[seat]]) >= trial._score(top), (c, top)
        c = rng.choice(choices)
        assert b.keep_trou(seat) if c == t.ACTION_PASS and b.can_keep_trou(seat) else expert_bot.apply_choice(b, seat, c)
assert jumps > 0

# Imitation : chaque annonce retenue refait exactement celle du bot ; les annonces sans equivalent restent rares.
kept = lost = replayed = 0
for _ in range(300):
    hands, dealer, trou = next(source)
    taught, trace = [], []
    ref = t.auction({}, hands, dealer, trou, trace=trace, taught=taught)
    assert len(taught) == len(trace)
    lost += sum(row[3] is None for row in taught)
    kept += len(taught)
    dead = any(row[3] == t.ACTION_PASS and not isinstance(said[1], tuple) and said[1] != t.ACTION_PASS for row, said in zip(taught, trace))
    if not dead and all(row[3] is not None for row in taught):
        replayed += 1
        b = t.Bidding(dealer)
        if trou is not None:
            members = (trou["declarer"], trou["partner"])
            b.seed_trou(trou, tuple(s for s in members if s in expert_bot.trou_speakers(trou, hands)))
        for seat, obs, mask, action in taught:
            assert b.turn == seat and mask[action]
            c = t.to_apply(b, seat, action)
            assert b.keep_trou(seat) if c == t.ACTION_PASS and b.can_keep_trou(seat) else expert_bot.apply_choice(b, seat, c)
        assert t.same_auction(b, ref)
assert lost < 0.002 * kept and replayed > 150, (lost, kept, replayed)
# Les deux tailles apprennent a imiter, et se rechargent a l'identique depuis leur etat.
skipped, data = t.lessons((5, 150))
data = {k: torch.from_numpy(v).repeat_interleave(8, 0) for k, v in data.items()}  # assez de pas pour apprendre ces lignes
torch.manual_seed(0)
for deep in (False, True):
    small = t.new_net(deep)
    t.imitate(small, data)
    with torch.no_grad():
        logits = small(data["obs"])[0].masked_fill(~data["mask"], -1e9)
        assert (logits.argmax(1) == data["action"]).float().mean() > 0.7
        assert torch.equal(t.load(small.state_dict())(data["obs"])[0], small(data["obs"])[0])
        # Meme calcul que le reseau retenu par l'essai 1.
        if deep:
            from scripts.offline_inputs import Predictor
            ref = Predictor(data["obs"].shape[1], "3x512r")
            ref.layers.load_state_dict(small.trunk.state_dict())
            ref.out.load_state_dict(small.value_head.state_dict())
            assert torch.allclose(ref(data["obs"]), small(data["obs"])[1], atol=1e-5)

# Exploiteur : une copie de la cible gagne exactement 0 ; un seul siege apprend, les 3 autres sont la cible.
gains, seen = t.against_target((net.state_dict(), net.state_dict(), 7, 4))
assert len(gains) > 5 and not any(gains) and seen["cible"] == seen["exploiteur"]
gains, _ = t.against_target((small.state_dict(), net.state_dict(), 7, 4))
assert any(gains)
for _ in range(20):
    table, learners = t.pick_table(rng, net, small, ref)
    assert len(learners) == 1 and all(table[s] is (net if s in learners else ref) for s in range(4))

# Siege "plain" : le profil de la table est remis en place ensuite.
expert_bot.set_bid_params(expert_bot.PROFILES["joueur_0927"])
hands, dealer, trou = next(source)
t.auction({}, hands, dealer, trou, plain=0)
assert expert_bot.PROPOSE_MIN == 5
expert_bot.set_bid_params({})
print("OK (%d bluffs forces, %d sauts de misere, %d annonces du bot sans equivalent sur %d)" % (forced_n, jumps, lost, kept))
