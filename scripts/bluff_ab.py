"""Mesure (cloud seulement) : le bluff d'un joueur (Solo 6 sans la main) contre l'emballeur bot qui remonte toujours a 9.
Critere ecrit avant lancement : docs/mesures/bluff-emballage9-20261227.md.

Table du jeu aux 4 sieges (ExpertBot + routage, reseaux libre_*), paquets issus de vraies donnes jouees, recoupes
DEALS_PER_PACK fois.
  honnete : l'emballeur remonte de 8 a 9 ; gain de se coucher a la place, par plis surs de l'emballeur et contrat en tete.
  bluff   : un siege sans solo qui se coucherait sur l'emballage 8 adverse annonce Solo 6 puis se couche ; gain contre se
            coucher, face aux bots actuels ("remonte") et face a un emballeur qui se couche ("laisse").

Usage : python -u scripts/bluff_ab.py --minutes 30 --workers 4 --seed N
"""

import argparse
import collections
import multiprocessing as mp
import random
import sys
import time

sys.path.insert(0, ".")

import torch

from agents import expert_bot
from engine.bidding import ACTION_PASS, ACTION_RAISE, Bidding, bid_action_to_dict
from engine.cards import NUM_PLAYERS
from engine.trou import detect_trou
from engine.whisted import deal_whisted, gather_played, is_jeu_blanc
from scripts import ai_insights as game_ai
from scripts.expert_bid_ab import load_game_ai
from scripts.raise_on_top_ab import clustered, contract, points

SEED = 20261227
DEALS_PER_PACK = 10
MIN_N = 200
BLUFF_MAX_TRICKS = 5  # au-dela, le Solo 6 est honnete (SOLO_MIN)


def top_contract(b):
    return max(b._live_contracts(), key=b._score, default=None)


def raises_to_nine(b, seat, choice):
    ci = b.lie_contract_index[seat]
    if choice != ACTION_RAISE or ci == -1:
        return False
    c = b.contracts[ci]
    return c["type"] == "emballage" and c["level"] == 8 and seat == c["spokesperson"]


def bluff_of(b, seat, hand):
    """Le Solo 6 que ce siege peut annoncer sans en avoir la main, sur un emballage 8 adverse ; (id, plis) ou None."""
    c = top_contract(b)
    if b.lie_contract_index[seat] != -1 or c is None or c["type"] != "emballage" or c["level"] != 8:
        return None
    options = []
    for a in b.legal_action_ids(seat):
        info = bid_action_to_dict(a)
        if info["action"] == "solo" and info["level"] == 6:
            options.append((expert_bot.estimate_tricks(hand, info["suit"]), a))
    if not options or max(options)[0] > BLUFF_MAX_TRICKS:
        return None
    return max(options)[1], max(options)[0]


def auction(hands, dealer, trou, forced=None, fold=(), honest=None, bluffs=None):
    """forced = (siege, id) : a la premiere occasion de bluff, ce siege annonce id puis se couche toujours.
    fold : sieges qui se couchent au lieu de remonter de 8 a 9. honest / bluffs : listes a remplir."""
    b = Bidding(dealer)
    if trou is not None:
        b.seed_trou(trou, expert_bot.trou_speakers(trou, hands))
    bluffed = False
    while not b.finished:
        seat = b.turn
        hand = hands[seat]
        if bluffed and seat == forced[0]:
            choice = ACTION_PASS
        else:
            choice = game_ai.bid_route.route(expert_bot.choose_bid(b, seat, hand), game_ai.BIDDER.decide(b, seat, hand),
                                             hand, bidding=b)
            if choice == ACTION_PASS and bluffs is not None or forced is not None and not bluffed and seat == forced[0]:
                option = bluff_of(b, seat, hand) if choice == ACTION_PASS else None
                if option is not None and bluffs is not None:
                    bluffs.setdefault(seat, option)
                if option is not None and forced is not None:
                    choice, bluffed = forced[1], True
            if raises_to_nine(b, seat, choice):
                if honest is not None:
                    c = b.contracts[b.lie_contract_index[seat]]
                    honest.setdefault(seat, (expert_bot.estimate_tricks(hand, c["suit"]), game_ai.contract_key(top_contract(b))))
                if seat in fold:
                    choice = ACTION_PASS
        if not expert_bot.apply_choice(b, seat, choice):
            raise AssertionError("enchere illegale %r siege %d" % (choice, seat))
    return b


def chunk(args):
    seed, deadline = args
    torch.set_num_threads(1)
    rng = random.Random(seed)
    out = {"deals": 0, "packs": 0, "rows": [], "ends": collections.Counter()}
    pack = None
    while time.time() < deadline:
        dealer = rng.randrange(NUM_PLAYERS)
        hands = deal_whisted(pack, dealer, rng)
        pack = None
        if is_jeu_blanc(hands):
            continue
        b = auction(hands, dealer, detect_trou(hands))
        if b.general_pass:
            continue
        pack = gather_played(points(b, hands, dealer)[1], dealer)
        out["packs"] += 1
        cluster = (seed, out["packs"])
        for _ in range(DEALS_PER_PACK):
            dealer = rng.randrange(NUM_PLAYERS)
            hands = deal_whisted(pack, dealer, rng)
            if is_jeu_blanc(hands):
                continue
            out["deals"] += 1
            trou = detect_trou(hands)
            honest, bluffs = {}, {}
            ref_b = auction(hands, dealer, trou, honest=honest, bluffs=bluffs)
            if not honest and not bluffs:
                continue
            ref = points(ref_b, hands, dealer)[0]
            for seat, (own, top) in honest.items():
                pts = points(auction(hands, dealer, trou, fold=(seat,)), hands, dealer)[0]
                for key in ("tous", "sur " + top):
                    for tricks in ("tous", min(own, 7)):
                        out["rows"].append((("honnete, se coucher", key, str(tricks)), cluster, pts[seat] - ref[seat]))
            for seat, (action, tricks) in bluffs.items():
                raised = {}
                b_up = auction(hands, dealer, trou, forced=(seat, action), honest=raised)
                up = points(b_up, hands, dealer)[0][seat] - ref[seat]
                others = tuple(s for s in range(NUM_PLAYERS) if s != seat)
                b_let = auction(hands, dealer, trou, forced=(seat, action), fold=others) if raised else b_up
                let = points(b_let, hands, dealer)[0][seat] - ref[seat] if raised else up
                out["ends"][("remonte", contract(b_up))] += 1
                out["ends"][("laisse", contract(b_let))] += 1
                for t in ("tous", str(tricks)):
                    out["rows"].append((("bluff, bots actuels", "plis du joueur", t), cluster, up))
                    out["rows"].append((("bluff, emballeur couche", "plis du joueur", t), cluster, let))
                for own, _ in raised.values():
                    own = str(min(own, 7))
                    out["rows"].append((("bluff, bots actuels", "plis de l'emballeur", own), cluster, up))
                    out["rows"].append((("bluff, emballeur couche", "plis de l'emballeur", own), cluster, let))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    load_game_ai(a.weights)
    deadline = time.time() + 60 * a.minutes
    args = [(a.seed + 1000 * i, deadline) for i in range(a.workers)]
    if a.workers == 1:
        parts = [chunk(args[0])]
    else:
        with mp.get_context("fork").Pool(a.workers) as pool:
            parts = pool.map(chunk, args)
    print("=== BLUFF graine %d : %d donnes, %d paquets ===" % (
        a.seed, sum(x["deals"] for x in parts), sum(x["packs"] for x in parts)))
    groups = collections.defaultdict(list)
    for x in parts:
        for r in x["rows"]:
            groups[r[0]].append(r)
    print("%-26s %-22s %-5s %8s %8s %6s %7s" % ("cas", "groupe", "plis", "n", "gain", "se", "z"))
    for key in sorted(groups):
        n, m, se = clustered(groups[key])
        print("%-26s %-22s %-5s %8d %+8.3f %6.3f %+7.1f%s" % (
            key + (n, m, se, m / se if se else 0.0, "" if n >= MIN_N else "  n < %d" % MIN_N)))
    ends = sum((x["ends"] for x in parts), collections.Counter())
    for mode in ("remonte", "laisse"):
        total = sum(v for (m, _), v in ends.items() if m == mode)
        print("contrat final apres le bluff, emballeur qui %s :" % mode, ", ".join(
            "%s %.1f %%" % (k, 100.0 * v / total) for (m, k), v in ends.most_common() if m == mode))
    print("BLUFF_DONE")


if __name__ == "__main__":
    main()
