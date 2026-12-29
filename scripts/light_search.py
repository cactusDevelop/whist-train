"""Simuler peu avant d'annoncer (8 donnes, cartes jouees par l'ExpertBot) : reste-t-il un gain ? Mesure seule, sans entrainement. Criteres
ecrits avant lancement : docs/mesures/simulation-legere-20261229.md.

Table de scripts/habit_ceiling.py : un joueur simule (une habitude parmi NAMES), l'IA etudiee, 2 IA telles quelles. L'IA etudiee ne sait rien
du joueur : elle le prend pour le bot du jeu. Les donnes simulees sont jouees par l'ExpertBot, la vraie donne par les cartes du jeu.

Usage : python -u scripts/light_search.py --state a.pt --minutes 30 --part 1 --raw legere_1.json.gz
        python scripts/light_search.py --merge legere_*.json.gz
"""

import argparse
import collections
import contextlib
import gzip
import json
import math
import multiprocessing as mp
import random
import sys
import time

sys.path.insert(0, ".")

import torch

from engine.bidding import Bidding
from engine.cards import NUM_PLAYERS
from scripts import ai_insights as game_ai
from scripts import bid_margin as m
from scripts import habit_ceiling as h
from scripts.expert_bid_ab import load_game_ai
from scripts.free_bid_table import clustered, line
from scripts.train_free_bid import auction, deals, load, next_pack, same_auction, warm_net

SEED = 2_800_000_000  # jamais vues
PART = 1_000_000
GOAL = 0.05
h.HABITS["bot du jeu"] = {}  # apres NAMES : une croyance de l'IA, pas une habitude jouee


@contextlib.contextmanager
def expert_cards():
    saved, game_ai.hybrid_applies = game_ai.hybrid_applies, lambda contract, seat: False
    try:
        yield
    finally:
        game_ai.hybrid_applies = saved


def study(log, hands, dealer, nets, seat, human, b, pts, draw):
    """-> une etape par decision, au format de bid_margin.report : [(annonce, probabilite, gain simule, erreur type, gain reel)]"""
    steps = []
    for i, (before, who, _, action, probs) in enumerate(log):
        if who != seat:
            continue
        others = [a for a in probs.argsort(descending=True).tolist() if probs[a] > 0][:m.TOP]
        others = [a for a in others if a != action]
        if not others:
            continue
        with expert_cards():
            gains, different = h.simulate(log[i], log[:i], [action] + others, hands, dealer, nets, human, h.Player("bot du jeu"), random.Random(draw + i))
        noted = []
        for a, d in gains.items():
            mean = sum(d) / len(d)
            se = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / different)
            x = m.deviate(before, seat, a, hands, nets, draw + i)
            noted.append((a, float(probs[a]), mean, se, 0.0 if same_auction(x, b) else m.points(x, hands, dealer)[0][seat] - pts[seat]))
        steps.append({"notees": noted})
    return steps


def block(seed):
    rng, rows = random.Random(seed), []
    source, net = deals(rng), h.STATE["net"]
    item = next(source)
    for k in range(h.BLOCK):
        hands, dealer, trou = item
        seat, human = rng.sample(range(NUM_PLAYERS), 2)
        draw, habit = rng.randrange(2 ** 31), h.NAMES[k % len(h.NAMES)]
        nets = {s: net for s in range(NUM_PLAYERS)}
        torch.manual_seed(draw)
        if trou is not None:  # donnes a Trou non etudiees : comptees 0
            b, steps = auction(nets, hands, dealer, trou), []
            pts, game = m.points(b, hands, dealer)
        else:
            nets[human], log = h.Player(habit), []
            b = m.finish(Bidding(dealer), hands, nets, log)
            pts, game = m.points(b, hands, dealer)
            steps = study(log, hands, dealer, nets, seat, human, b, pts, draw)
        rows.append({"bloc": seed, "habitude": habit, "etapes": steps})
        item = source.send(next_pack(b, game, dealer))
    return rows


def gains(rows, c):
    rule = m.search_rule(c)
    return [(r["bloc"], pick[4] if pick else 0.0) for r in rows for pick in [m.first_change(r, rule)]]


def bounds(pairs):
    _, mean, se = clustered([(None, b, v) for b, v in pairs])
    return mean, mean - 1.645 * se, mean + 1.645 * se


def split(rows):
    """Parts impaires : choix de c ; parts paires : jugement."""
    halves = [], []
    for r in rows:
        halves[(r["bloc"] - SEED) // PART % 2 == 0].append(r)
    return halves


def verdict(rows):
    choice, judged = split(rows)
    c = max(m.RULES, key=lambda c: bounds(gains(choice, c))[0])
    _, low, high = bounds(gains(judged, c))
    return c, "SUITE" if low > GOAL else "ARRET" if high < GOAL else "NON TRANCHE"


def report(rows):
    choice, judged = split(rows)
    print("%d donnes (choix %d, jugement %d)" % (len(rows), len(choice), len(judged)))
    if not choice or not judged:
        choice = judged = rows
        print("une seule moitie : pas de verdict")
    for c in m.RULES:
        line("c = %.1f, choix" % c, gains(choice, c))
        line("c = %.1f, jugement" % c, gains(judged, c))
    c, result = verdict(rows) if judged is not rows else (1.5, None)
    changed = [(r["bloc"], p) for r in judged for p in [m.first_change(r, m.search_rule(c))] if p]
    print("--- c = %.1f, jugement : %.1f %% des donnes changees ---" % (c, 100 * len(changed) / len(judged)))
    line("donnes changees, gain reel", [(b, p[4]) for b, p in changed])
    line("donnes changees, gain annonce par la simulation", [(b, p[2]) for b, p in changed])
    for name in h.NAMES:
        line(name, gains([r for r in judged if r["habitude"] == name], c))
    if result:
        print("VERDICT : %s (c = %.1f)" % (result, c))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", help="sans : depart chaud, essai du script")
    p.add_argument("--minutes", type=float, default=30, help="plus aucun bloc commence apres")
    p.add_argument("--part", type=int, default=1)
    p.add_argument("--tries", type=int, default=60)
    p.add_argument("--keep", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--raw")
    p.add_argument("--merge", nargs="+")
    a = p.parse_args()
    rows = []
    if a.merge:
        for path in a.merge:
            with gzip.open(path, "rt", encoding="utf8") as f:
                rows += json.load(f)
        assert len({r["bloc"] for r in rows}) * h.BLOCK == len(rows), "donnes en double"
        return report(rows)
    start = time.time()
    load_game_ai(a.weights)
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    h.STATE.update(net=load(torch.load(a.state, map_location="cpu")["net"] if a.state else warm_net().state_dict()), tries=a.tries, keep=a.keep)
    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers) as pool:
        h.STATE["shapes"] = m.shape_ratio(sum(pool.map(m.shape_block, [m.SEED + 900_000_000 + i for i in range(8)]), collections.Counter()))
    first = SEED + a.part * PART
    with ctx.Pool(a.workers) as pool:
        for i in range(0, PART, 2 * a.workers):
            if time.time() - start > 60 * a.minutes:
                break
            for part in pool.imap(block, range(first + i, first + i + 2 * a.workers)):
                rows += part
            print("%d donnes, %.0f s" % (len(rows), time.time() - start), flush=True)
    if a.raw:
        with gzip.open(a.raw, "wt", encoding="utf8") as f:
            json.dump(rows, f)
    report(rows)
    print("LIGHT_SEARCH_DONE")


if __name__ == "__main__":
    main()
