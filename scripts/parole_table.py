"""Table entiere : tous les bots passent la parole au lieu de se coucher et repondent selon la regle, contre aujourd'hui. Mesure seule (cloud).
Criteres ecrits avant lancement : docs/mesures/table-passe-parole-20261229.md.

Un joueur simule (--human) et 3 bots du jeu. Chaque donne est rejouee avec chaque regle de scripts/parole_answer.py. On lit les points du
JOUEUR, qu'il soit partenaire ou adversaire, et le nombre d'annonces (rythme).

Usage : python -u scripts/parole_table.py --minutes 25 --seed 1 --human joueur_1027 --raw t_1.json.gz
        python scripts/parole_table.py --merge t_*.json.gz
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
from engine.bidding import ACTION_PASS, ACTION_PASS_PAROLE, Bidding
from engine.cards import NUM_PLAYERS
from engine.trou import detect_trou
from engine.whisted import deal_whisted, gather_played, is_jeu_blanc
from scripts import parole_ab as ab
from scripts import parole_answer as pa
from scripts.expert_bid_ab import load_game_ai
from scripts.free_bid_table import clustered
from scripts.raise_on_top_ab import points

SEED = 3_300_000_000  # jamais vues
RULES = ("niveau", *pa.MINIMUM)  # le 29/12 a 18 h 40 : pa.RULES
FIELDS = ("donnes", "points du joueur", "points des bots", "annonces", "passes parole", "encheres changees")


def decide(b, seat, hands, human, rule):
    ci = b.lie_contract_index[seat]
    if rule is not None and seat != human and ci != -1:
        c = b.contracts[ci]
        if c.get("parole_pending") and c["declarer"] == seat:
            cell = pa.cell_of(b, pa.SAID, (c["spokesperson"], seat), hands)
            level = pa.respond(rule, cell) if cell[2] <= 13 else pa.PASS
            return ACTION_PASS if level == pa.PASS else expert_bot._raise(b, seat, c, level)
    choice = ab.decide(b, seat, hands[seat], human)
    return ACTION_PASS_PAROLE if rule is not None and seat != human and ab.folds(b, seat, choice) else choice


def auction(hands, dealer, trou, human, rule):
    b, log = Bidding(dealer), []
    if trou is not None:
        b.seed_trou(trou, expert_bot.trou_speakers(trou, hands))
    while not b.finished:
        seat = b.turn
        choice = decide(b, seat, hands, human, rule)
        log.append((seat, choice))
        if not expert_bot.apply_choice(b, seat, choice):
            raise AssertionError("enchere illegale %r siege %d" % (choice, seat))
    return b, log


def chunk(args):
    seed, deadline = args
    torch.set_num_threads(1)
    rng, pack, rows, block = random.Random(seed), None, [], 0
    while time.time() < deadline:
        out = {rule: [0.0] * len(FIELDS) for rule in RULES}
        for _ in range(200):
            dealer, human = rng.randrange(NUM_PLAYERS), rng.randrange(NUM_PLAYERS)
            hands = deal_whisted(pack, dealer, rng)
            pack = None
            if is_jeu_blanc(hands):
                continue
            trou = detect_trou(hands)
            ref_b, ref_log = auction(hands, dealer, trou, human, None)
            ref, game = points(ref_b, hands, dealer)
            pack = gather_played(game, dealer) if game is not None else None
            done = {}
            for rule in RULES:
                b, log = auction(hands, dealer, trou, human, rule)
                key = tuple(log)
                if log == ref_log:
                    done[key] = ref
                elif key not in done:
                    done[key] = points(b, hands, dealer)[0]
                pts = done[key]
                for i, x in enumerate((1, pts[human] - ref[human], sum(pts) - pts[human] - sum(ref) + ref[human], len(log) - len(ref_log),
                                       sum(c == ACTION_PASS_PAROLE for _, c in log) - sum(c == ACTION_PASS_PAROLE for _, c in ref_log), log != ref_log)):
                    out[rule][i] += x
        rows += [["%d-%d" % (seed, block), rule, *v] for rule, v in out.items()]
        block += 1
    return rows


def per_deal(rows, rule, column, minus=None):
    """-> moyenne par donne, erreur type entre blocs de 200 donnes"""
    base = {r[0]: r[column] for r in rows if r[1] == minus}
    part = [(r[0], r[2], r[column] - base.get(r[0], 0.0)) for r in rows if r[1] == rule and r[2]]
    size = sum(x[1] for x in part) / len(part)
    _, mean, se = clustered([(None, b, v) for b, _, v in part])
    return mean / size, se / size


def report(files):
    for human in sorted({f["human"] for f in files}):
        rows = [r for f in files if f["human"] == human for r in f["rows"]]
        rules = list(dict.fromkeys(r[1] for r in rows))
        print("=== joueur : %s, %d donnes ===" % (human, sum(r[2] for r in rows if r[1] == rules[0])))
        for rule in rules:
            mean, se = per_deal(rows, rule, 3)
            print("  %-38s points du joueur par donne %+.4f +-%.4f [%+.4f ; %+.4f] ; bots %+.4f ; pour 100 donnes : %+.1f annonces, %+.1f passes parole, %.1f encheres changees" % (
                rule, mean, se, mean - 1.645 * se, mean + 1.645 * se, per_deal(rows, rule, 4)[0], *(100 * per_deal(rows, rule, c)[0] for c in (5, 6, 7))))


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
    print("PAROLE_TABLE_DONE")


if __name__ == "__main__":
    main()
