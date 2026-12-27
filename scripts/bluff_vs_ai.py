"""Mesure (cloud) : pourquoi un bluffeur force perd contre 3 IA d'enchere libre alors qu'il gagne contre 3 bots (essai 0).
Criteres ecrits avant lancement : docs/mesures/bluff-contre-ia-20261227.md.

Memes donnes et meme siege bluffeur (un bot qui se coucherait sur l'emballage 8 adverse, annonce Solo 6, puis se couche), contre
3 IA puis contre 3 bots. Chaque bluff est range selon la reponse de l'emballeur, puis du proposeur, et selon qui joue a la fin.

Usage : python -u scripts/bluff_vs_ai.py --state free_bid.pt --minutes 15 --seed N   (sans --state : depart chaud, essai)
"""

import argparse
import collections
import multiprocessing as mp
import random
import sys
import time

sys.path.insert(0, ".")

import torch

from agents.bid_route import bid_label
from engine.cards import NUM_PLAYERS
from engine.trou import detect_trou
from engine.whisted import deal_whisted, gather_played, is_jeu_blanc
from scripts.expert_bid_ab import load_game_ai
from scripts.raise_on_top_ab import clustered, contract, points
from scripts.train_free_bid import auction, load, warm_net

SEED = 271227
DEALS_PER_PACK = 10
TABLES = ("IA", "bots")
STAY = ("pass", "pass_parole", "wait")


def answers(trace, forced):
    """-> reponse de l'emballeur, puis du proposeur, a la premiere annonce Solo 6 du bluffeur."""
    at = next(i for i, (seat, choice, _) in enumerate(trace) if (seat, choice) == forced)
    pack = trace[at][2]
    said = {who: [bid_label(c, suit=False) for s, c, _ in trace[at + 1:] if s == pack[who]] for who in ("partner", "declarer")}
    first, second = said["partner"], said["declarer"]
    if not first:
        return "emballeur jamais interroge"
    if first[0] == "pass_parole":
        if not second:
            return "parole, proposeur jamais interroge"
        if second[0] not in STAY:
            return "parole, proposeur remonte"
        alone = any(x not in STAY for x in first[1:])
        return "parole, proposeur couche, emballeur %s" % ("part seul" if alone else "couche")
    if first[0] == "pass":
        return "emballeur couche, proposeur %s" % ("part seul" if any(x not in STAY for x in second) else "couche")
    return "emballeur remonte"


def bluff_case(ai, hands, dealer, trou, seat, draw):
    """-> None sans occasion, sinon (issue, contrat final, points sans bluff, points avec bluff) du siege `seat`."""
    bluffs, trace = {}, []
    torch.manual_seed(draw)  # memes tirages dans les deux encheres : identiques jusqu'au bluff
    base = auction(ai, hands, dealer, trou, bluffs=bluffs)
    if seat not in bluffs:
        return None
    forced = (seat, bluffs[seat][0])
    torch.manual_seed(draw)
    b = auction(ai, hands, dealer, trou, forced=forced, trace=trace)
    c = b.locked_contract
    plays = not b.general_pass and c["type"] == "solo" and c["declarer"] == seat
    way = answers(trace, forced) + (" -> bluffeur joue" if plays else "")
    return way, "Solo 6 du bluffeur" if plays else contract(b), points(base, hands, dealer)[0][seat], points(b, hands, dealer)[0][seat]


def chunk(args):
    state, seed, deadline = args
    net, rng = load(state), random.Random(seed)
    out = {"deals": 0, "packs": 0, "rows": []}
    pack = None
    while time.time() < deadline:
        dealer = rng.randrange(NUM_PLAYERS)
        hands = deal_whisted(pack, dealer, rng)
        pack = None
        if is_jeu_blanc(hands):
            continue
        b = auction({}, hands, dealer, detect_trou(hands))
        if b.general_pass:
            continue
        pack = gather_played(points(b, hands, dealer)[1], dealer)
        out["packs"] += 1
        for _ in range(DEALS_PER_PACK):
            dealer = rng.randrange(NUM_PLAYERS)
            hands = deal_whisted(pack, dealer, rng)
            seat, draw = rng.randrange(NUM_PLAYERS), rng.randrange(2 ** 31)
            if is_jeu_blanc(hands):
                continue
            out["deals"] += 1
            trou = detect_trou(hands)
            cases = {t: bluff_case({s: net for s in range(NUM_PLAYERS) if s != seat} if t == "IA" else {},
                                   hands, dealer, trou, seat, draw) for t in TABLES}
            for t, case in cases.items():
                if case is not None:
                    out["rows"].append((t, (seed, out["packs"]), None not in cases.values()) + case)
    return out


def table(rows, column):
    """{groupe: (part, gain moyen, points sans bluff, points avec bluff, n)}"""
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r[column]].append(r)
    return {k: (len(g) / len(rows), sum(r[6] - r[5] for r in g) / len(g), sum(r[5] for r in g) / len(g),
                sum(r[6] for r in g) / len(g), len(g)) for k, g in groups.items()}


def split(ia, bots):
    """Ecart de gain IA - bots = effet des reponses (parts differentes) + effet des points a reponse egale. Un groupe absent d'un
    cote prend le gain de l'autre : tout son ecart va aux reponses."""
    answers_part = points_part = 0.0
    for k in set(ia) | set(bots):
        a, b = ia.get(k), bots.get(k)
        a, b = a or (0.0, b[1]), b or (0.0, a[1])
        answers_part += (a[0] - b[0]) * (a[1] + b[1]) / 2
        points_part += (a[1] - b[1]) * (a[0] + b[0]) / 2
    return answers_part, points_part


def report(name, rows):
    by = {t: [r for r in rows if r[0] == t] for t in TABLES}
    print("--- %s ---" % name)
    for t in TABLES:
        if len(by[t]) < 2:
            print("%s : n %d, trop peu" % (t, len(by[t])))
            return
        n, m, se = clustered([(t, r[1], r[6] - r[5]) for r in by[t]])
        print("%-5s gain du bluff %+.3f +-%.3f (n %d) ; points sans bluff %+.3f, avec bluff %+.3f" % (
            t, m, se, n, sum(r[5] for r in by[t]) / n, sum(r[6] for r in by[t]) / n))
    for title, column in (("reponse", 3), ("contrat final", 4)):
        cells = {t: table(by[t], column) for t in TABLES}
        for t in TABLES:
            print("%s, table %s : part, gain moyen, apport au gain, points sans bluff, points avec, n" % (title, t))
            for k, (share, gain, off, on, n) in sorted(cells[t].items(), key=lambda x: -x[1][0]):
                print("  %-62s %5.1f %% %+8.2f %+8.3f %+8.2f %+8.2f %6d" % (k, 100 * share, gain, share * gain, off, on, n))
        a, p = split(cells["IA"], cells["bots"])
        print("ecart IA - bots par %s : %+.3f = parts %+.3f + points a issue egale %+.3f" % (title, a + p, a, p))
    sys.stdout.flush()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state")
    p.add_argument("--minutes", type=float, default=15)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    load_game_ai(a.weights)
    ck = torch.load(a.state, map_location="cpu") if a.state else {"net": warm_net().state_dict(), "deals": 0}
    deadline = time.time() + 60 * a.minutes
    args = [(ck["net"], a.seed + 1000 * i, deadline) for i in range(a.workers)]
    if a.workers == 1:
        parts = [chunk(args[0])]
    else:
        with mp.get_context("fork").Pool(a.workers) as pool:
            parts = pool.map(chunk, args)
    rows = [r for x in parts for r in x["rows"]]
    print("=== BLUFF CONTRE IA graine %d : IA entrainee sur %d donnes ; %d donnes, %d paquets ===" % (
        a.seed, ck["deals"], sum(x["deals"] for x in parts), sum(x["packs"] for x in parts)))
    report("toutes les occasions", rows)
    report("occasions communes aux deux tables", [r for r in rows if r[2]])
    print("BLUFF_IA_DONE")


def test():
    a, b = {"x": (0.75, 2.0), "y": (0.25, -8.0)}, {"x": (0.5, 4.0), "z": (0.5, 1.0)}
    got = split(a, b)
    assert abs(sum(got) - ((1.5 - 2.0) - (2.0 + 0.5))) < 1e-9, got
    pack = {"partner": 1, "declarer": 2}
    for after, want in (
            ([(1, 3)], "emballeur remonte"), ([(1, 1), (2, 1)], "emballeur couche, proposeur couche"),
            ([(1, 1), (2, 13)], "emballeur couche, proposeur part seul"), ([(1, 2), (2, 3)], "parole, proposeur remonte"),
            ([(1, 2), (2, 1), (1, 13)], "parole, proposeur couche, emballeur part seul"),
            ([(1, 2), (2, 1), (1, 1)], "parole, proposeur couche, emballeur couche"), ([(3, 1)], "emballeur jamais interroge")):
        assert answers([(2, 4, None), (1, 8, None), (0, 12, pack)] + [x + (None,) for x in after], (0, 12)) == want, want


if __name__ == "__main__":
    test()
    main()
