"""A/B (cloud seulement) : relances des bots au-dessus du contrat en tete (expert_bot.RAISE_ON_TOP). Critere ecrit avant
lancement : docs/mesures/relances-20261226.md.

Table du jeu aux 4 sieges (ExpertBot + routage, reseaux libre_*), paquets issus de vraies donnes jouees, recoupes
DEALS_PER_PACK fois. La reference = la regle actuelle aux 4 sieges. Pour chaque siege, la variante a ce siege seul ;
l'enchere est rejouee seulement si le siege aurait choisi autre chose sur le chemin de reference (sinon gain = 0 exact).
  A : RAISE_ON_TOP ; B : A + la cellule de routage (raise+1, pass) etendue aux sauts de relance (hors passe parole).
Et la table entiere en A et en B : annonces sous le contrat en tete (attendu 0), redonnes, contrats.

Usage : python -u scripts/raise_on_top_ab.py --minutes 30 --workers 4 --seed N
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
from agents.bid_route import BID_ROUTE
from engine.bidding import ACTION_PASS, ACTION_WAIT, Bidding, bid_action_to_dict
from engine.cards import NUM_PLAYERS
from engine.trou import detect_trou
from engine.whisted import deal_whisted, gather_played, is_jeu_blanc
from scripts import ai_insights as game_ai
from scripts.expert_bid_ab import load_game_ai

SEED = 20261226
DEALS_PER_PACK = 10
VARIANTS = ("A", "B")
CELLS_B = BID_ROUTE | {("raise_to_%d" % lv, "pass") for lv in range(8, 14)}


def decide(b, seat, hand, mode, net):
    """`net` : le choix du reseau, le meme pour tous les modes."""
    expert_bot.RAISE_ON_TOP = mode != "ref"
    e = expert_bot.choose_bid(b, seat, hand)
    ci = b.lie_contract_index[seat]
    parole = ci != -1 and b.contracts[ci].get("parole_pending", False)
    choice = game_ai.bid_route.route(e, net, hand, CELLS_B if mode == "B" and not parole else BID_ROUTE, bidding=b)
    expert_bot.RAISE_ON_TOP = False
    return choice


def under_top(b, seat, choice):
    if choice in (ACTION_PASS, ACTION_WAIT) or choice == expert_bot.KEEP_TROU:
        return False
    if not isinstance(choice, tuple) and bid_action_to_dict(choice)["action"] not in ("raise", "misere"):
        return False
    ci = b.lie_contract_index[seat]
    return ci != -1 and b._is_dominated(ci)


def auction(hands, dealer, trou, modes, watch=None, low=None):
    """`watch` : ensemble rempli de (siege, variante) qui auraient choisi autre chose que la reference."""
    b = Bidding(dealer)
    if trou is not None:
        b.seed_trou(trou, expert_bot.trou_speakers(trou, hands))
    while not b.finished:
        seat = b.turn
        net = game_ai.BIDDER.decide(b, seat, hands[seat])
        choice = decide(b, seat, hands[seat], modes[seat], net)
        if watch is not None:
            watch.update((seat, v) for v in VARIANTS if decide(b, seat, hands[seat], v, net) != choice)
        if not expert_bot.apply_choice(b, seat, choice):
            raise AssertionError("enchere illegale %r siege %d" % (choice, seat))
        if low is not None and under_top(b, seat, choice):
            low[0] += 1
    return b


CARDS = None  # fonction (b, hands, dealer, siege humain) -> (points, jeu) : carte du jeu actuel (scripts/after_corrector.py, use_current_cards)


def points(b, hands, dealer, seat=None):
    """seat : siege de l'IA notee ; avec CARDS, un autre siege, fixe par sa main, joue sans correcteur, comme l'humain."""
    if b.general_pass:
        return [0.0] * NUM_PLAYERS, None
    if CARDS is not None:
        return CARDS(b, hands, dealer, None if seat is None else (seat + 1 + sum(hands[seat]) % 3) % NUM_PLAYERS)
    game, _, _, pts = game_ai.play(b, hands, dealer, True)
    return pts, game


def chunk(args):
    seed, deadline = args
    torch.set_num_threads(1)
    rng = random.Random(seed)
    out = {"deals": 0, "packs": 0, "rows": [], "low": collections.Counter(), "contracts": collections.Counter()}
    pack = None
    while time.time() < deadline:
        dealer = rng.randrange(NUM_PLAYERS)
        hands = deal_whisted(pack, dealer, rng)
        pack = None
        if is_jeu_blanc(hands):
            continue
        b = auction(hands, dealer, detect_trou(hands), ["ref"] * NUM_PLAYERS)
        if b.general_pass:
            continue
        pack = gather_played(points(b, hands, dealer)[1], dealer)
        out["packs"] += 1
        for _ in range(DEALS_PER_PACK):
            dealer = rng.randrange(NUM_PLAYERS)
            hands = deal_whisted(pack, dealer, rng)
            if is_jeu_blanc(hands):
                continue
            out["deals"] += 1
            trou = detect_trou(hands)
            watch, low = set(), [0]
            ref_b = auction(hands, dealer, trou, ["ref"] * NUM_PLAYERS, watch, low)
            out["low"]["ref"] += low[0]
            ref = points(ref_b, hands, dealer)[0] if watch else None
            for v in VARIANTS:
                changed = sorted(s for s, w in watch if w == v)
                for seat in changed:
                    modes = ["ref"] * NUM_PLAYERS
                    modes[seat] = v
                    pts = points(auction(hands, dealer, trou, modes), hands, dealer)[0]
                    out["rows"].append((v, (seed, out["packs"]), pts[seat] - ref[seat]))
                low = [0]
                full = auction(hands, dealer, trou, [v] * NUM_PLAYERS, low=low) if changed else ref_b
                out["low"][v] += low[0]
                out["contracts"][(v, contract(full))] += 1
            out["contracts"][("ref", contract(ref_b))] += 1
    return out


def contract(b):
    return "redonne" if b.general_pass else game_ai.contract_key(b.locked_contract)


def clustered(rows):
    """-> n, moyenne du gain, se groupee par paquet."""
    n = len(rows)
    m = sum(r[2] for r in rows) / n
    sums = collections.defaultdict(float)
    for r in rows:
        sums[r[1]] += r[2] - m
    g = len(sums)
    return n, m, math.sqrt(sum(x * x for x in sums.values()) * g / (g - 1)) / n if g > 1 else 0.0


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
    deals = sum(x["deals"] for x in parts)
    low = sum((x["low"] for x in parts), collections.Counter())
    kinds = sum((x["contracts"] for x in parts), collections.Counter())
    print("=== RAISE_ON_TOP graine %d : %d donnes, %d paquets ===" % (a.seed, deals, sum(x["packs"] for x in parts)))
    print("annonces sous le contrat en tete (table entiere) :", {m: low[m] for m in ("ref",) + VARIANTS})
    for v in VARIANTS:
        rows = [r for x in parts for r in x["rows"] if r[0] == v]
        if not rows:
            print("%s : aucune decision changee" % v)
            continue
        n, m, se = clustered(rows)
        print("%s : %d siege-donnes changees ; gain %+.3f se %.3f z %+.1f par siege-donne changee ; %+.4f par donne et siege" % (
            v, n, m, se, m / se if se else 0.0, m * n / (4 * deals)))
    print("contrat (table entiere)".ljust(24) + "".join(("%s %%" % m).rjust(10) for m in ("ref",) + VARIANTS))
    for k in sorted({k for _, k in kinds}):
        print(k.ljust(24) + "".join("%10.3f" % (100.0 * kinds[(m, k)] / deals) for m in ("ref",) + VARIANTS))
    print("RAISE_ON_TOP_DONE")


if __name__ == "__main__":
    main()
