"""Mesure (cloud seulement) : quand un bot membre du Trou gagne-t-il a annoncer au-dessus ? (regle whist-4-it du
2026-12-26, Bidding.trou_voice ; les bots sont encore muets.) Critere ecrit avant lancement :
docs/mesures/trou-surenchere-20261226.md.

Table du jeu aux 4 sieges (scripts/ai_insights : ExpertBot + routage, reseaux libre_*). Paquets reels : chaque paquet
vient d'une donne jouee par cette table, puis recoupe DEALS_PER_PACK fois. Pour chaque donne a Trou, chaque membre et
chaque annonce plausible au-dessus du Trou : on impose l'annonce a son 1er tour, puis la table finit l'enchere et joue.
Gain = vrais points (annonce) - vrais points (Trou muet, comme aujourd'hui), meme donne ; se groupee par paquet.
Compte aussi les annonces des bots restees sous le contrat en tete (misere rejointe ou relance trop basse).

Usage : python -u scripts/trou_overbid_ab.py --minutes 30 --workers 4 --seed N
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

from agents import expert_bot
from engine.bidding import ACTION_PASS, ACTION_WAIT, Bidding, bid_action_to_dict
from engine.cards import NUM_PLAYERS
from engine.trou import detect_trou
from engine.whisted import deal_whisted, gather_played, is_jeu_blanc
from scripts import ai_insights as game_ai
from scripts.expert_bid_ab import load_game_ai

SEED = 20261226
DEALS_PER_PACK = 40
MARGINS = (-1, 0, 1)  # plis estimes - niveau ; bornes : en dessous on n'essaie pas, au-dessus on regroupe
MIN_N = 200
Z_MAIN = 3.0


def candidates(hand):
    """-> [(groupe, id d'action)] : annonces au-dessus du Trou que la main peut soutenir, a verifier legales."""
    out = []
    slack = expert_bot.misere_slack(hand)
    fits = expert_bot.misere_kinds_for(hand)
    for a in range(24, 48):
        info = bid_action_to_dict(a)
        if info["action"] == "misere" and info["kind"] in ("grande", "etalee"):
            if info["kind"] in fits:
                out.append(("misere-%s main conforme" % info["kind"], a))
            elif slack <= expert_bot.MISERE_SLACK_MAX[info["kind"]] + 1:
                out.append(("misere-%s un cran sous la regle" % info["kind"], a))
        elif info["action"] in ("abondance", "solo_chelem"):
            level = info.get("level", 13)
            if level < 10 or not expert_bot.solo_suit_ok(hand, info["suit"], level):
                continue
            margin = expert_bot.estimate_tricks(hand, info["suit"]) - level
            if margin >= MARGINS[0]:
                margin = max(m for m in MARGINS if m <= margin)
                out.append(("solo-%d marge %+d%s" % (level, margin, "+" if margin == MARGINS[-1] else ""), a))
    return out


def on_top(b, seat):
    ci = b.lie_contract_index[seat]
    return ci == -1 or not b._is_dominated(ci)


def bid(hands, dealer, trou, force=None, low=None):
    """Enchere du jeu ; force=(membre du Trou, id) : son 1er tour. -> Bidding, ou None si `force` est illegal."""
    b = Bidding(dealer)
    if trou is not None:
        b.seed_trou(trou, (force[0],) if force else ())
    while not b.finished:
        seat = b.turn
        if force is not None and seat == force[0]:
            if force[1] not in b.legal_action_ids(seat):
                return None
            choice, force = force[1], None
        else:
            e = expert_bot.choose_bid(b, seat, hands[seat])
            choice = game_ai.bid_route.route(e, game_ai.BIDDER.decide(b, seat, hands[seat]), hands[seat], bidding=b)
        if not expert_bot.apply_choice(b, seat, choice):
            raise AssertionError("enchere illegale %r siege %d" % (choice, seat))
        if low is not None and choice not in (ACTION_PASS, ACTION_WAIT) and not on_top(b, seat):
            info = {"action": "raise"} if isinstance(choice, tuple) else bid_action_to_dict(choice)
            if info["action"] != "pass_parole":
                low[info["action"]] += 1
    return b


def points(b, hands, dealer):
    if b.general_pass:
        return [0.0] * NUM_PLAYERS
    return game_ai.play(b, hands, dealer, True)[3]


def chunk(args):
    seed, deadline = args
    torch.set_num_threads(1)
    rng = random.Random(seed)
    out = {"deals": 0, "trous": 0, "packs": 0, "auctions": 0, "low": collections.Counter(), "rows": []}
    pack = None
    while time.time() < deadline:
        # une donne jouee par la table -> paquet ramasse realiste
        dealer = rng.randrange(NUM_PLAYERS)
        hands = deal_whisted(pack, dealer, rng)
        if is_jeu_blanc(hands):
            pack = None
            continue
        b = bid(hands, dealer, detect_trou(hands), low=out["low"])
        out["auctions"] += 1
        if b.general_pass:
            pack = None
            continue
        pack = gather_played(game_ai.play(b, hands, dealer, True)[0], dealer)
        out["packs"] += 1
        cluster = (seed, out["packs"])
        for _ in range(DEALS_PER_PACK):
            dealer = rng.randrange(NUM_PLAYERS)
            hands = deal_whisted(pack, dealer, rng)
            if is_jeu_blanc(hands):
                continue
            out["deals"] += 1
            trou = detect_trou(hands)
            if trou is None:
                continue
            out["trous"] += 1
            ref = None
            for role in ("declarer", "partner"):
                seat = trou[role]
                for group, action in candidates(hands[seat]):
                    forced = bid(hands, dealer, trou, force=(seat, action))
                    if forced is None:
                        continue
                    if ref is None:
                        ref = points(bid(hands, dealer, trou), hands, dealer)
                    pts = points(forced, hands, dealer)
                    out["rows"].append((group, role, cluster, pts[seat] - ref[seat], ref[seat]))
    return out


def clustered(rows):
    """-> n, moyenne du gain, se groupee par paquet."""
    n = len(rows)
    m = sum(r[3] for r in rows) / n
    sums = collections.defaultdict(float)
    for r in rows:
        sums[r[2]] += r[3] - m
    g = len(sums)
    se = math.sqrt(sum(x * x for x in sums.values()) * g / (g - 1)) / n if g > 1 else 0.0
    return n, m, se


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    load_game_ai(a.weights)
    deadline = time.time() + 60 * a.minutes
    with mp.get_context("fork").Pool(a.workers) as pool:
        parts = pool.map(chunk, [(a.seed + 1000 * i, deadline) for i in range(a.workers)])
    total = {k: sum(x[k] for x in parts) for k in ("packs", "deals", "trous", "auctions")}
    low = sum((x["low"] for x in parts), collections.Counter())
    rows = [r for x in parts for r in x["rows"]]
    print("=== TROU_OVERBID graine %d : %s, %d annonces essayees ===" % (a.seed, total, len(rows)))
    print("annonces de bot sous le contrat en tete : %s sur %d encheres" % (dict(low), total["auctions"]))
    print("%-36s %-9s %7s %9s %7s %7s %9s  %s" % ("annonce", "membre", "n", "gain", "se", "z", "pts Trou", "critere"))
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r[0], r[1])].append(r)
    for key in sorted(groups):
        n, m, se = clustered(groups[key])
        z = m / se if se > 0 else 0.0
        verdict = "n < %d" % MIN_N if n < MIN_N else "OUI" if z > Z_MAIN else "non"
        print("%-36s %-9s %7d %+9.2f %7.2f %+7.1f %+9.2f  %s" % (
            key + (n, m, se, z, sum(r[4] for r in groups[key]) / n, verdict)))
    print("TROU_OVERBID_DONE")


if __name__ == "__main__":
    main()
