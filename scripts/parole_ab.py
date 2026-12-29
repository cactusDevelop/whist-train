"""Passer la parole au proposeur au lieu de se coucher (cloud seulement). Criteres ecrits avant lancement :
docs/mesures/passe-parole-20261229.md.

Table du jeu (ExpertBot + routage, cartes hybrides), regles strictes des propositions du 29/12. Une fois sur deux, un siege est un joueur
simule (profil joueur_1027, jamais change). A la premiere decision ou un bot emballeur se couche alors qu'il pourrait passer la parole, la
donne est rejouee avec le passe parole a sa place : seuls lui et son proposeur suivent la regle essayee, les autres restent tels quels.

Usage : python -u scripts/parole_ab.py --minutes 25 --seed 1 --raw parole_1.json.gz
        python scripts/parole_ab.py --merge parole_*.json.gz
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
from engine import bidding as rules
from engine.bidding import ACTION_PASS, ACTION_PASS_PAROLE, Bidding
from engine.cards import NUM_PLAYERS
from engine.trou import detect_trou
from engine.whisted import deal_whisted, gather_played, is_jeu_blanc
from scripts import ai_insights as game_ai
from scripts.expert_bid_ab import load_game_ai
from scripts.free_bid_table import clustered, line
from scripts.raise_on_top_ab import points

SEED = 2_900_000_000
DEALS_PER_PACK = 10
HUMAN = expert_bot.PROFILES["joueur_1027"]
# Ce que fait un proposeur BOT a qui on passe la parole. Un joueur simule garde son profil.
VARIANTS = {
    "tel quel": {},  # plafond 9 : il ne peut presque jamais monter
    "deduit du niveau": {"PAROLE_CAP": 13},
    "suppose 3 plis": {"PAROLE_CAP": 13, "PAROLE_ASSUMED": 3},
    "suppose 2 plis": {"PAROLE_CAP": 13, "PAROLE_ASSUMED": 2},
    "suppose 1 pli": {"PAROLE_CAP": 13, "PAROLE_ASSUMED": 1},
}


def decide(b, seat, hand, human, pair=(), params=None):
    if seat == human:
        expert_bot.set_bid_params(HUMAN)
        try:
            return expert_bot.choose_bid(b, seat, hand)
        finally:
            expert_bot.set_bid_params({})
    expert_bot.set_bid_params(params or {} if seat in pair else {})
    try:
        e = expert_bot.choose_bid(b, seat, hand)
    finally:
        expert_bot.set_bid_params({})
    choice = game_ai.bid_route.route(e, game_ai.BIDDER.decide(b, seat, hand), hand, bidding=b)
    if pair and seat == pair[0] and folds(b, seat, choice):
        return ACTION_PASS_PAROLE
    return choice


def folds(b, seat, choice):
    """Se couche alors qu'il pourrait passer la parole, et qu'un emballage peut encore depasser le contrat en tete."""
    return choice == ACTION_PASS and b.can_pass_parole(seat) and expert_bot._raise_target(b, b.contracts[b.lie_contract_index[seat]]) <= 13


def auction(hands, dealer, trou, human, pair=(), params=None):
    """-> (enchere, (emballeur, proposeur) du premier abandon, passes parole des bots)"""
    b, first, said = Bidding(dealer), None, 0
    if trou is not None:
        b.seed_trou(trou, expert_bot.trou_speakers(trou, hands))
    while not b.finished:
        seat = b.turn
        choice = decide(b, seat, hands[seat], human, pair, params)
        if first is None and seat != human and folds(b, seat, choice):
            first = seat, b.contracts[b.lie_contract_index[seat]]["declarer"]
        said += choice == ACTION_PASS_PAROLE and seat != human
        if not expert_bot.apply_choice(b, seat, choice):
            raise AssertionError("enchere illegale %r siege %d" % (choice, seat))
    return b, first, said


def won_by(b, pair):
    c = b.locked_contract
    return not b.general_pass and c["type"] == "emballage" and {c["declarer"], c["partner"]} == set(pair)


def chunk(args):
    seed, deadline = args
    torch.set_num_threads(1)
    rules.STRICT_PROPOSALS = True
    rng, rows, count, pack, packs = random.Random(seed), [], collections.Counter(), None, 0
    while time.time() < deadline:
        dealer = rng.randrange(NUM_PLAYERS)
        hands = deal_whisted(pack, dealer, rng)
        pack = None
        if is_jeu_blanc(hands):
            continue
        b, _, _ = auction(hands, dealer, detect_trou(hands), None)
        if b.general_pass:
            continue
        pack, packs = gather_played(points(b, hands, dealer)[1], dealer), packs + 1
        for _ in range(DEALS_PER_PACK):
            dealer = rng.randrange(NUM_PLAYERS)
            hands = deal_whisted(pack, dealer, rng)
            if is_jeu_blanc(hands):
                continue
            human = rng.randrange(NUM_PLAYERS) if rng.random() < 0.5 else None
            trou = detect_trou(hands)
            ref_b, pair, said = auction(hands, dealer, trou, human)
            count["donnes"] += 1
            count["passe parole aujourd'hui"] += said
            if pair is None:
                continue
            ref, suit = points(ref_b, hands, dealer)[0], ref_b.own_suit[pair[1]]
            sure = expert_bot.estimate_tricks(hands[pair[1]], suit)
            for name, params in VARIANTS.items():
                if pair[1] == human and params:
                    continue  # un joueur simule garde son profil : toutes les variantes seraient egales
                x, _, _ = auction(hands, dealer, trou, human, pair, params)
                pts, won = points(x, hands, dealer)[0], won_by(x, pair)
                rows.append(["%d-%d" % (seed, packs), name, pair[1] == human, sure, pts[pair[0]] - ref[pair[0]], pts[pair[1]] - ref[pair[1]],
                             won, won and pts[pair[0]] > 0])
    return rows, count


def of(rows, name, human):
    return [r for r in rows if r[1] == name and r[2] == human]


def bounds(rows):
    """Gain par cas de la paire, bornes a 95 %."""
    _, mean, se = clustered([(None, r[0], r[4] + r[5]) for r in rows])
    return mean, mean - 1.645 * se, mean + 1.645 * se


def part_of(row):
    return (int(row[0].split("-")[0]) - SEED) // 1_000_000


def verdict(rows):
    """Variante choisie sur les parts impaires, jugee sur les paires."""
    choice, judged = ([r for r in rows if part_of(r) % 2 == k] for k in (1, 0))
    best = max(VARIANTS, key=lambda v: bounds(of(choice, v, False))[0])
    out = {}
    for label, part in (("bot proposeur", of(judged, best, False)), ("joueur proposeur", of(judged, "tel quel", True))):
        _, low, high = bounds(part)
        out[label] = "GAGNE" if low > 0 else "PERD" if high < 0 else "NON TRANCHE"
    return best, out


def report(rows, count):
    deals = count["donnes"]
    cases = len(of(rows, "tel quel", False)) + len(of(rows, "tel quel", True))
    print("%d donnes ; passe parole des bots aujourd'hui, %.3f pour 100 donnes ; abandons qui deviendraient un passe parole %.2f %%" % (
        deals, 100 * count["passe parole aujourd'hui"] / deals, 100 * cases / deals))
    for human in (False, True):
        print("=== proposeur : %s ===" % ("joueur simule" if human else "bot"))
        for name in VARIANTS if not human else ("tel quel",):
            part = of(rows, name, human)
            if len(part) < 2:
                print("  %s : %d cas" % (name, len(part)))
                continue
            won = [r for r in part if r[6]]
            print("--- %s : l'emballage est repris %.1f %%, reussi %.1f %% de ces fois" % (
                name, 100 * len(won) / len(part), 100 * sum(r[7] for r in won) / max(1, len(won))))
            line("paire, points par cas", [(r[0], r[4] + r[5]) for r in part])
            line("emballeur", [(r[0], r[4]) for r in part])
            line("proposeur", [(r[0], r[5]) for r in part])
            for label, keep in (("6 plis ou moins", lambda s: s <= 6), ("7 plis", lambda s: s == 7), ("8 plis", lambda s: s == 8), ("9 plis ou plus", lambda s: s >= 9)):
                line("  paire, main du proposeur : " + label, [(r[0], r[4] + r[5]) for r in part if keep(r[3])])
    if {part_of(r) % 2 for r in rows} == {0, 1}:
        print("VERDICT : %s, %s" % verdict(rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=25)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--seed", type=int, default=1, help="numero de part")
    p.add_argument("--raw")
    p.add_argument("--merge", nargs="+")
    a = p.parse_args()
    rows, count = [], collections.Counter()
    if a.merge:
        for path in a.merge:
            with gzip.open(path, "rt", encoding="utf8") as f:
                part = json.load(f)
            rows += part["rows"]
            count.update(part["count"])
        return report(rows, count)
    load_game_ai(a.weights)
    deadline = time.time() + 60 * a.minutes
    args = [(SEED + a.seed * 1_000_000 + i, deadline) for i in range(a.workers)]
    if a.workers == 1:
        parts = [chunk(args[0])]
    else:
        with mp.get_context("fork").Pool(a.workers) as pool:
            parts = pool.map(chunk, args)
    for r, c in parts:
        rows += r
        count.update(c)
    if a.raw:
        with gzip.open(a.raw, "wt", encoding="utf8") as f:
            json.dump({"rows": rows, "count": count}, f)
    report(rows, count)
    print("PAROLE_AB_DONE")


if __name__ == "__main__":
    main()
