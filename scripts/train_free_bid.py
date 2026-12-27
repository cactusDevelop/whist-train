"""IA D'ENCHERE LIBRE (demande utilisateur 27/12 : « entrainer des IAs libres pour qu'elles trouvent ce genre de
comportement d'elles-memes », a propos du bluff). PPO sur les vrais points de la donne, vraies regles ; ni imitation, ni
garde-fou, ni recompense de bluff. Le jeu de la carte reste celui du jeu (ai_insights.play).

L'annonce est TIREE selon les probabilites du reseau, a l'entrainement comme a la mesure (l'argmax ne peut pas melanger,
donc ni bluffer ni se mefier de facon imprevisible).
Entree : observation d'enchere + qui a annonce quoi (ses proposition et contrat, par siege relatif), visible par le joueur.
Tables : SELF_PLAY des donnes entre 4 copies de l'IA (toutes apprennent), sinon 1 ou 2 sieges IA contre les bots du jeu.
Depart : --start chaude (reseau exporte, colonnes nouvelles nulles) ou zero (reseau neuf).

Bilan (debut et fin, donnes fixes jamais vues a l'entrainement) : points de l'IA a un siege contre le bot du jeu a ce siege ;
frequence de ses bluffs (Solo 6 a 5 plis ou moins sur un emballage 8 adverse) ; remontees de 8 a 9 sur un Solo 6, par plis
surs ; gain d'un bluffeur force contre 3 IA (+2.26 contre 3 bots, docs/mesures/bluff-emballage9-20261227.md).

Usage : python -u scripts/train_free_bid.py --minutes 45 --start zero --out free_bid.pt
"""

import argparse
import collections
import math
import multiprocessing as mp
import random
import sys
import time

sys.path.insert(0, ".")

import torch

from agents import bid_ppo, expert_bot, ppo
from agents.network import PolicyValueNet
from engine.bidding import (
    _RAISE_TO_BASE, ACTION_PASS, ACTION_RAISE, LADDER, NUM_BID_ACTIONS, Bidding, bid_action_to_dict, legal_action_ids_with_hand,
    negatives_above, observation,
)
from engine.cards import NUM_PLAYERS
from engine.trou import detect_trou
from engine.whisted import deal_whisted, gather_played, is_jeu_blanc
from scripts import ai_insights as game_ai
from scripts.bluff_ab import bluff_of, top_contract
from scripts.expert_bid_ab import load_game_ai
from scripts.raise_on_top_ab import points

SELF_PLAY = 0.5
ROUND_SECONDS = 20
LR, ENTROPY, MINIBATCH = 3e-4, 0.01, 512
EVAL_SEED = 990_000_000
KEYS = sorted(LADDER, key=LADDER.get)
SEAT_DIM = 8 + len(KEYS)
EXTRA_DIM = NUM_PLAYERS * SEAT_DIM


def full_observation(b, seat, hand):
    out = list(observation(b, seat, hand))
    for rel in range(NUM_PLAYERS):
        s = (seat + rel) % NUM_PLAYERS
        block = [0.0] * SEAT_DIM
        if b.own_suit[s] is not None:
            block[b.own_suit[s]] = 1.0
        ci = b.lie_contract_index[s]
        if ci != -1:
            c = b.contracts[ci]
            if c.get("suit") is not None:
                block[4 + c["suit"]] = 1.0
            block[8 + KEYS.index(b._ladder_key(c))] = 1.0
        out += block
    return out


def legal_mask(b, seat, hand):
    """Annonces permises par la regle : legales pour le moteur, et jamais sous le contrat en tete. Se coucher = garder le Trou
    quand il est en tete."""
    ids = legal_action_ids_with_hand(b, seat, hand)
    ci = b.lie_contract_index[seat]
    target = None
    if ci != -1 and b.contracts[ci]["type"] in ("emballage", "solo"):
        target = expert_bot._raise_target(b, b.contracts[ci])
    mask = torch.zeros(NUM_BID_ACTIONS, dtype=torch.bool)
    for a in ids:
        info = bid_action_to_dict(a)
        if a == ACTION_RAISE:
            c = b.contracts[ci]
            ok = c["level"] + 1 >= target if target is not None else expert_bot.misere_on_top(b, negatives_above(c["kind"])[0])
        elif a >= _RAISE_TO_BASE:
            ok = info["level"] >= target
        else:
            ok = info["action"] != "misere" or expert_bot.misere_on_top(b, info["kind"])
        mask[a] = ok
    if b.can_keep_trou(seat):
        mask[ACTION_PASS] = True
    return mask


def new_net():
    dealt = Bidding(0)
    return PolicyValueNet(len(full_observation(dealt, 0, list(range(13)))), NUM_BID_ACTIONS)


def warm_net():
    """Le reseau d'enchere exporte, meme calcul : colonnes ajoutees nulles."""
    old = game_ai.BIDDER.net.state_dict()
    net = new_net()
    sd = {k: v.clone() for k, v in old.items()}
    w = sd["trunk.0.weight"]
    sd["trunk.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], EXTRA_DIM)], dim=1)
    net.load_state_dict(sd)
    return net


def auction(net, hands, dealer, trou, ai, steps=None, seen=None, forced=None, bluffs=None):
    """ai : sieges de l'IA. steps[siege] : decisions a apprendre. seen : compteurs de comportement de l'IA. forced / bluffs :
    comme scripts/bluff_ab.py (bluffeur impose, puis couche ; occasions de bluff relevees)."""
    b = Bidding(dealer)
    if trou is not None:
        members = (trou["declarer"], trou["partner"])
        bots = expert_bot.trou_speakers(trou, hands)
        b.seed_trou(trou, tuple(s for s in members if s in ai or s in bots))
    bluffed = False
    while not b.finished:
        seat, hand = b.turn, hands[b.turn]
        if bluffed and seat == forced[0]:
            choice = ACTION_PASS
        elif seat in ai:
            mask = legal_mask(b, seat, hand)
            obs = torch.tensor(full_observation(b, seat, hand), dtype=torch.float32)
            with torch.no_grad():
                choice, logp, value = net.act(obs, mask)
            if steps is not None:
                steps[seat].append((obs, mask, choice, logp, value, None, 0.0))
            if seen is not None:
                record(seen, b, seat, hand, choice)
        else:
            choice = game_ai.bid_route.route(expert_bot.choose_bid(b, seat, hand), game_ai.BIDDER.decide(b, seat, hand),
                                             hand, bidding=b)
        if choice == ACTION_PASS and (bluffs is not None or forced is not None and seat == forced[0] and not bluffed):
            option = bluff_of(b, seat, hand)
            if option is not None and bluffs is not None:
                bluffs.setdefault(seat, option)
            if option is not None and forced is not None:
                choice, bluffed = forced[1], True
        ok = b.keep_trou(seat) if choice == ACTION_PASS and b.can_keep_trou(seat) else expert_bot.apply_choice(b, seat, choice)
        if not ok:
            raise AssertionError("enchere illegale %r siege %d" % (choice, seat))
    return b


def record(seen, b, seat, hand, choice):
    option = bluff_of(b, seat, hand)
    if option is not None:
        info = bid_action_to_dict(choice)
        seen["bluff possible"] += 1
        seen["bluff fait"] += info["action"] == "solo" and expert_bot.estimate_tricks(hand, info["suit"]) <= 5
    ci = b.lie_contract_index[seat]
    if ci != -1:
        c, top = b.contracts[ci], top_contract(b)
        if c["type"] == "emballage" and c["level"] == 8 and seat == c["spokesperson"] and b._ladder_key(top) == "solo-6":
            own = min(6, max(2, expert_bot.estimate_tricks(hand, c["suit"])))
            seen[("solo6", own)] += 1
            seen[("remonte", own)] += choice not in (ACTION_PASS,)


def deals(rng):
    """Donnes a la suite : paquet de la donne precedente, comme en jeu. L'appelant rend le paquet par send()."""
    pack = None
    while True:
        dealer = rng.randrange(NUM_PLAYERS)
        hands = deal_whisted(pack, dealer, rng)
        pack = None
        if not is_jeu_blanc(hands):
            pack = yield hands, dealer, detect_trou(hands)


def next_pack(b, game, dealer):
    return None if b.general_pass else gather_played(game, dealer)


def load(state):
    torch.set_num_threads(1)
    net = new_net()
    net.load_state_dict(state)
    net.eval()
    return net


def collect(args):
    state, seed, seconds = args
    net, rng = load(state), random.Random(seed)
    torch.manual_seed(seed)
    buffer, n = bid_ppo.new_buffer(), 0
    source = deals(rng)
    item, end = next(source), time.time() + seconds
    while time.time() < end:
        hands, dealer, trou = item
        ai = range(NUM_PLAYERS) if rng.random() < SELF_PLAY else rng.sample(range(NUM_PLAYERS), rng.choice((1, 2)))
        steps = {s: [] for s in ai}
        b = auction(net, hands, dealer, trou, set(ai), steps)
        pts, game = points(b, hands, dealer)
        for s in ai:
            bid_ppo.record_seat(buffer, steps[s], pts[s])
        n += 1
        item = source.send(next_pack(b, game, dealer))
    packed = {k: torch.stack(buffer[k]) for k in ("obs", "mask")}
    packed.update(logp=torch.stack(buffer["logp"]), action=buffer["action"], ret=buffer["ret"], adv=buffer["adv"])
    return n, {k: (v.numpy() if hasattr(v, "numpy") else v) for k, v in packed.items()}


def evaluate(args):
    state, seed, seconds = args
    net, rng = load(state), random.Random(seed)
    torch.manual_seed(seed)
    out = {"gain": [], "bluffeur": [], "bots": collections.Counter(), "entre elles": collections.Counter()}
    source = deals(rng)
    item, end = next(source), time.time() + seconds
    while time.time() < end:
        hands, dealer, trou = item
        ref_b = auction(net, hands, dealer, trou, set())
        ref, game = points(ref_b, hands, dealer)
        seat = rng.randrange(NUM_PLAYERS)
        pts = points(auction(net, hands, dealer, trou, {seat}, seen=out["bots"]), hands, dealer)[0]
        out["gain"].append(pts[seat] - ref[seat])
        auction(net, hands, dealer, trou, set(range(NUM_PLAYERS)), seen=out["entre elles"])
        others, bluffs = set(range(NUM_PLAYERS)) - {seat}, {}
        base = auction(net, hands, dealer, trou, others, bluffs=bluffs)
        if seat in bluffs:
            forced = auction(net, hands, dealer, trou, others, forced=(seat, bluffs[seat][0]))
            out["bluffeur"].append(points(forced, hands, dealer)[0][seat] - points(base, hands, dealer)[0][seat])
        item = source.send(next_pack(ref_b, game, dealer))
    return out


def mean(xs):
    if len(xs) < 2:
        return "n %d" % len(xs)
    m = sum(xs) / len(xs)
    return "%+.3f +-%.3f (n %d)" % (m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs)), len(xs))


def bilan(pool, workers, net, name, seconds):
    parts = pool.map(evaluate, [(net.state_dict(), EVAL_SEED + i, seconds) for i in range(workers)])
    print("=== BILAN %s ===" % name)
    print("  IA a un siege, contre le bot du jeu a ce siege (points/donne) :", mean([x for p in parts for x in p["gain"]]))
    print("  bluffeur force contre 3 IA (contre 3 bots : +2.26) :", mean([x for p in parts for x in p["bluffeur"]]))
    for table in ("bots", "entre elles"):
        c = sum((p[table] for p in parts), collections.Counter())
        print("  table %s : bluff Solo 6 %d fois sur %d occasions (%.1f %%) ; remontee sur Solo 6 par plis surs : %s" % (
            table, c["bluff fait"], c["bluff possible"], 100.0 * c["bluff fait"] / max(1, c["bluff possible"]),
            ", ".join("%d%s : %.0f %% (n %d)" % (k, "-" if k == 2 else "+" if k == 6 else "", 100.0 * c[("remonte", k)] / c[("solo6", k)],
                                                c[("solo6", k)]) for k in range(2, 7) if c[("solo6", k)])), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=45)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--start", choices=("chaude", "zero"), default="zero")
    p.add_argument("--out", default="free_bid.pt")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    end = time.time() + 60 * a.minutes
    load_game_ai(a.weights)
    torch.manual_seed(a.seed)
    net = warm_net() if a.start == "chaude" else new_net()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    eval_s = 60 * a.minutes / 10
    context = mp.get_context("fork" if sys.platform != "win32" else "spawn")
    # shortcut: sous Windows, un seul processus (essai) ; passer a fork des que l'entrainement tourne sous Linux
    pool = context.Pool(a.workers) if sys.platform != "win32" else type("Seq", (), {"map": staticmethod(lambda f, xs: [f(x) for x in xs])})
    bilan(pool, a.workers, net, "depart (%s)" % a.start, eval_s)
    total, rounds = 0, 0
    while time.time() < end - eval_s - 1.5 * ROUND_SECONDS:
        rounds += 1
        parts = pool.map(collect, [(net.state_dict(), a.seed * 10_000_000 + rounds * 100 + i, min(ROUND_SECONDS, eval_s))
                                   for i in range(a.workers)])
        total += sum(n for n, _ in parts)
        cat = {k: [x for _, d in parts for x in (torch.from_numpy(d[k]) if hasattr(d[k], "shape") else d[k])] for k in parts[0][1]}
        torch.set_num_threads(a.workers)
        s = ppo.update(net, opt, cat["obs"], cat["mask"], cat["action"], cat["logp"], cat["ret"], cat["adv"],
                       return_scale=bid_ppo.RETURN_SCALE, minibatch_size=MINIBATCH, entropy_coef=ENTROPY)
        torch.save({"net": net.state_dict(), "optimizer": opt.state_dict(), "deals": total}, a.out)
        if rounds % 5 == 1:
            print("tour %d : %d donnes, %d decisions, entropie %.3f, valeur %.3f" % (
                rounds, total, len(cat["action"]), s["entropy"], s["value_loss"]), flush=True)
    bilan(pool, a.workers, net, "fin (%s, %d donnes)" % (a.start, total), eval_s)
    print("FREE_BID_DONE")


if __name__ == "__main__":
    main()
