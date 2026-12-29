"""Prochaine version du jeu contre celle des joueurs : reseau d'annonce (routage) remis dans les exports + passe parole. Mesure seule (cloud).
Criteres ecrits avant lancement : docs/mesures/prochaine-version-20261229.md.

Un joueur simule (--human) et 3 bots classiques ; chaque donne est rejouee avec chaque version des bots. Points du JOUEUR, selon qu'il finit dans
le camp du declarant ou en face, et rythme.

Usage : python -u scripts/next_version.py --minutes 25 --seed 1 --human joueur_1027 --raw v_1.json.gz
        python scripts/next_version.py --merge v_*.json.gz
"""

import argparse
import gzip
import json
import multiprocessing as mp
import random
import sys
import time

sys.path.insert(0, ".")

import torch

from agents import expert_bot
from engine.bidding import Bidding
from engine.cards import NUM_PLAYERS
from engine.trou import detect_trou
from engine.whisted import deal_whisted, gather_played, is_jeu_blanc
from scripts import parole_ab as ab
from scripts.expert_bid_ab import load_game_ai
from scripts.parole_table import per_deal
from scripts.raise_on_top_ab import points
from scripts.train import declarer_role_and_seats

SEED = 3_500_000_000  # jamais vues
NOW, NEXT = "actuelle", "prochaine"
ARMS = {NOW: (False, False), "routage seul": (True, False), "passe parole seul": (False, True), NEXT: (True, True)}  # (routage, passe parole)
FIELDS = ("donnes", "points du joueur", "dont quand il defend", "annonces", "encheres changees", "passe generale")
KINDS = ("emballage", "solo", "misere", "trou")  # puis, par version : nombre et reussis, contrats joues par des bots, le joueur en defense


def decide(b, seat, hand, human, routed, parole):
    if seat == human or routed:
        choice = ab.decide(b, seat, hand, human)
    else:
        choice = expert_bot.choose_bid(b, seat, hand)
    return expert_bot.parole_rule(b, seat, hand, choice) if parole and seat != human else choice


def auction(hands, dealer, trou, human, arm):
    b, log = Bidding(dealer), []
    if trou is not None:
        b.seed_trou(trou, expert_bot.trou_speakers(trou, hands))
    while not b.finished:
        seat = b.turn
        choice = decide(b, seat, hands[seat], human, *ARMS[arm])
        log.append((seat, choice))
        if not expert_bot.apply_choice(b, seat, choice):
            raise AssertionError("enchere illegale %r siege %d" % (choice, seat))
    return b, log


def chunk(args):
    seed, deadline = args
    torch.set_num_threads(1)
    rng, pack, rows, block = random.Random(seed), None, [], 0
    while time.time() < deadline:
        out = {arm: [0.0] * (len(FIELDS) + 2 * len(KINDS)) for arm in ARMS}
        for _ in range(200):
            dealer, human = rng.randrange(NUM_PLAYERS), rng.randrange(NUM_PLAYERS)
            hands = deal_whisted(pack, dealer, rng)
            pack = None
            if is_jeu_blanc(hands):
                continue
            trou, done, ref_log = detect_trou(hands), {}, None
            for arm in ARMS:
                b, log = auction(hands, dealer, trou, human, arm)
                key = tuple(log)
                if key not in done:
                    done[key] = points(b, hands, dealer)
                pts, game = done[key]
                if arm == NOW:
                    ref_log = log
                    pack = gather_played(game, dealer) if game is not None else None
                c = b.locked_contract
                camp = () if c is None else declarer_role_and_seats(c)[1]
                for i, x in enumerate((1, pts[human], 0 if human in camp else pts[human], len(log), log != ref_log, b.general_pass)):
                    out[arm][i] += x
                if camp and human not in camp:
                    k = len(FIELDS) + 2 * KINDS.index(c["type"])
                    out[arm][k] += 1
                    out[arm][k + 1] += max(pts[s] for s in camp) > 0
        rows += [["%d-%d" % (seed, block), arm, *v] for arm, v in out.items()]
        block += 1
    return rows


def report(files):
    for human in sorted({f["human"] for f in files}):
        rows = [r for f in files if f["human"] == human for r in f["rows"]]
        print("=== joueur : %s, %d donnes ===" % (human, sum(r[2] for r in rows if r[1] == NOW)))
        for arm, minus in [(a, NOW) for a in ARMS if a != NOW] + [(NEXT, "routage seul")]:
            mean, se = per_deal(rows, arm, 3, minus)
            print("  %-18s - %-13s points du joueur par donne %+.4f +-%.4f [%+.4f ; %+.4f] ; dont en defense %+.4f ; pour 100 donnes : %+.1f annonces, %.1f encheres changees contre l'actuelle, %+.2f passes generales" % (
                arm, minus, mean, se, mean - 1.645 * se, mean + 1.645 * se, per_deal(rows, arm, 4, minus)[0], 100 * per_deal(rows, arm, 5, minus)[0],
                100 * per_deal(rows, arm, 6)[0], 100 * per_deal(rows, arm, 7, minus)[0]))
        for arm in ARMS:
            t = [sum(r[2 + i] for r in rows if r[1] == arm) for i in range(len(FIELDS) + 2 * len(KINDS))]
            print("  %-18s joueur en defense, pour 100 donnes : %s" % (arm, " ; ".join("%s %.1f (reussi %.1f %%)" % (
                kind, 100 * t[len(FIELDS) + 2 * i] / t[0], 100 * t[len(FIELDS) + 2 * i + 1] / max(1, t[len(FIELDS) + 2 * i])) for i, kind in enumerate(KINDS))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=25)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--seed", type=int, default=1, help="numero de part")
    p.add_argument("--human", default="joueur_1027", help="profil du joueur simule (expert_bot.PROFILES)")
    p.add_argument("--raw")
    p.add_argument("--merge", nargs="+")
    a = p.parse_args()
    if a.merge:
        files = []
        for path in a.merge:
            with gzip.open(path, "rt", encoding="utf8") as f:
                files.append(json.load(f))
        return report(files)
    ab.HUMAN = expert_bot.PROFILES[a.human]  # avant le fork
    load_game_ai(a.weights)
    deadline = time.time() + 60 * a.minutes
    with mp.get_context("fork").Pool(a.workers) as pool:
        rows = sum(pool.map(chunk, [(SEED + a.seed * 1_000_000 + i, deadline) for i in range(a.workers)]), [])
    if a.raw:
        with gzip.open(a.raw, "wt", encoding="utf8") as f:
            json.dump({"human": a.human, "rows": rows}, f)
    report([{"human": a.human, "rows": rows}])
    print("NEXT_VERSION_DONE")


if __name__ == "__main__":
    main()
