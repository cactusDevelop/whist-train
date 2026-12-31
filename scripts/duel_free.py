"""Duel de deux IA d'enchere libre : la nouvelle peut-elle remplacer l'ancienne dans « Coriaces » ? Mesure seule. Criteres ecrits avant
lancement : docs/mesures/duel-coriaces-20261229.md.

1. Au meme siege, memes donnes et memes tirages, contre 3 bots puis contre 3 anciennes (scripts/search_pilot.py::fresh_block).
2. Table reelle : le meme humain simule (montees tirees par l'ancienne dans les deux bras) avec 3 nouvelles, contre 3 anciennes.

Usage : python -u scripts/duel_free.py --old a.pt --new b.pt --deals 25000 --part 1 --raw duel_1.json.gz
        python scripts/duel_free.py --merge duel_*.json.gz
"""

import argparse
import collections
import gzip
import json
import multiprocessing as mp
import random
import sys
import time

sys.path.insert(0, ".")

import torch

from agents import expert_bot
from engine.cards import NUM_PLAYERS
from scripts import free_bid_table as f
from scripts import search_pilot as s
from scripts import train_free_bid
from scripts.expert_bid_ab import load_game_ai
from scripts.free_bid_table import clustered, line
from scripts.train_free_bid import auction, load, next_pack, same_auction, warm_net

SEED = 2_500_000_000  # jamais vues : apprentissage et verdicts des tours sous 2.2e9
PROFILES = f.HUMANS[:2]
GOAL, MARGIN, MAX_SE = 0.05, -0.10, 0.03
PLACES = ("lie a une IA, declarants", "seul declarant", "contre lui, apres un emballage avec une IA", "contre lui, sans lien", "redonne")


def place(b, seat, decl):
    if b.general_pass:
        return 4
    if seat in decl:
        return 0 if len(decl) > 1 and b.locked_contract["type"] != "misere" else 1
    return 2 if any(c["type"] == "emballage" and seat in (c["declarer"], c["partner"]) for c in b.contracts) else 3


def human_block(seed):
    """-> [(profil, bloc, [points, place, emballages reussis] avec 3 anciennes, idem avec 3 nouvelles)]"""
    rng, out = random.Random(seed), []
    source = f.deals(rng)
    item = next(source)
    for _ in range(s.FRESH_BLOCK):
        hands, dealer, trou = item
        seat, draw = rng.randrange(NUM_PLAYERS), rng.randrange(2 ** 31)
        for profile in PROFILES:
            human, arms, first = (seat, expert_bot.PROFILES[profile], s.STATE["net"]), [], None
            for net in (s.STATE["net"], s.STATE["new"]):
                torch.manual_seed(draw)
                b = auction({x: net for x in range(NUM_PLAYERS) if x != seat}, hands, dealer, trou, human=human)
                if first is not None and same_auction(first[0], b):
                    arms.append(arms[0])
                    continue
                pts, game, decl = f.play(b, hands, dealer, human)
                first = first or (b, game)
                arms.append([pts[seat], place(b, seat, decl), [int(o) for o in f.declarer_successes(b.locked_contract, game, decl)] if f.role_of(b, seat, decl) else []])
            if profile == PROFILES[0]:
                follow = next_pack(*first, dealer)
            out.append((profile, seed, *arms))
        item = source.send(follow)
    return out


def report(rows, human):
    z = {}
    for table in ("bots", "IA"):
        mine = [x for x in rows if x[0] == table]
        line("1. nouvelle - ancienne au meme siege, contre 3 %s" % ("bots" if table == "bots" else "anciennes"), [(b, v) for _, b, v, _ in mine])
        print("      encheres differentes %.1f %%" % (100 * sum(x[3] for x in mine) / len(mine)))
        z[table] = clustered([(None, b, v) for _, b, v, _ in mine])[1:]
    (gain, se), (ia, ia_se) = z["bots"], z["IA"]
    low = ia - 1.645 * ia_se
    verdict = "NON CONCLUANT" if max(se, ia_se) > MAX_SE else "REUSSI" if gain >= GOAL and gain > 2 * se and low > MARGIN else "ECHOUE"
    print("VERDICT : %s (contre 3 bots %+.3f +-%.3f ; borne basse contre 3 anciennes %+.3f, marge %.2f)" % (verdict, gain, se, low, MARGIN))
    for profile in PROFILES:
        mine = [x for x in human if x[0] == profile]
        print("=== 2. humain simule %s avec 3 IA (%d donnes) ===" % (profile, len(mine)))
        line("nouvelles - anciennes : points de l'humain par donne", [(x[1], x[3][0] - x[2][0]) for x in mine])
        for arm, name in ((2, "anciennes"), (3, "nouvelles")):
            ok = [o for x in mine for o in x[arm][2]]
            print("  %s : emballages reussis avec lui %.1f %% (n %d)" % (name, 100 * sum(ok) / max(1, len(ok)), len(ok)))
        for k, label in enumerate(PLACES):
            print("  %-44s" % label + " ; ".join("%s %4.1f %% des donnes, %+.2f par cas" % (
                name, 100 * len(v) / len(mine), sum(v) / max(1, len(v))) for name, v in (
                (n, [x[arm][0] for x in mine if x[arm][1] == k]) for arm, n in ((2, "anciennes"), (3, "nouvelles")))))
            line("    part de l'ecart par donne", [(x[1], x[3][0] * (x[3][1] == k) - x[2][0] * (x[2][1] == k)) for x in mine])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old", help="sans : depart chaud, essai du script")
    p.add_argument("--new")
    p.add_argument("--deals", type=int, default=25000)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--raw")
    p.add_argument("--merge", nargs="+")
    p.add_argument("--current-bots", action="store_true", help="bots actuels du jeu : passe parole, sans reseau d'annonce")
    a = p.parse_args()
    rows, human = [], []
    if a.merge:
        for path in a.merge:
            with gzip.open(path, "rt", encoding="utf8") as g:
                x = json.load(g)
            rows += x["duel"]
            human += x["humain"]
        assert len({x[1] for x in rows if x[0] == "IA"}) * s.FRESH_BLOCK == sum(x[0] == "IA" for x in rows), "donnes en double"
        return report(rows, human)
    load_game_ai(a.weights)
    train_free_bid.CURRENT_BOTS = a.current_bots  # avant le fork
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    for key, path in (("net", a.old), ("new", a.new)):
        s.STATE[key] = load(torch.load(path, map_location="cpu")["net"] if path else warm_net().state_dict())
    start, seeds = time.time(), [SEED + a.part * 1_000_000 + i for i in range(a.deals // s.FRESH_BLOCK)]
    pool = mp.get_context("fork").Pool(a.workers) if a.workers > 1 else None
    for name, block, out, shift in (("duel", s.fresh_block, rows, 0), ("humain", human_block, human, 500_000)):
        jobs = [x + shift for x in seeds]
        for part in pool.imap(block, jobs) if pool else map(block, jobs):
            out += part
        print("%s : %d lignes, %.0f s" % (name, len(out), time.time() - start), flush=True)
    if a.raw:
        with gzip.open(a.raw, "wt", encoding="utf8") as g:
            json.dump({"duel": rows, "humain": human}, g)
    report(rows, human)
    print("DUEL_FREE_DONE")


if __name__ == "__main__":
    main()
