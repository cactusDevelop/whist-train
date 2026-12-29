"""Une IA d'enchere qui s'adapte vaut-elle la peine ? Plafond : ce que gagne une IA qui connait le taux de bluff exact de l'humain simule.
Mesure seule. Criteres ecrits avant lancement : docs/mesures/plafond-adaptation-20261229.md.

L'humain simule joue avec 3 IA. Bluff : Solo 6 sans la main sur un emballage 8 adverse, puis il se couche (scripts/bluff_ab.py::bluff_of).
Au Solo 6 (honnete ou bluff), l'IA qui parle pour l'emballage essaie chaque reponse, memes donnes et memes tirages. Un taux de bluff est
un poids sur les cas de bluff : une seule serie de donnes sert pour tous les taux.
Regle : une reponse par case (ce que l'IA voit de sa main), choisie sur une moitie des blocs, notee sur l'autre.

Usage : python -u scripts/bluff_ceiling.py --state a.pt --deals 25000 --part 1 --raw plafond_1.json.gz
        python scripts/bluff_ceiling.py --merge plafond_*.json.gz
"""

import argparse
import collections
import gzip
import json
import math
import multiprocessing as mp
import random
import sys
import time

sys.path.insert(0, ".")

import torch

from agents import expert_bot
from engine.bidding import ACTION_PASS, ACTION_RAISE, bid_action_to_dict
from engine.cards import NUM_PLAYERS, suit_of
from scripts import free_bid_table as f
from scripts.bluff_ab import top_contract
from scripts.expert_bid_ab import load_game_ai
from scripts.train_free_bid import auction, load, next_pack, same_auction, warm_net

SEED = 2_600_000_000  # jamais vues
BLOCK = 100
PROFILES = f.HUMANS[:2]
RATES = (0.0, 0.25, 0.5, 0.75, 1.0)
KEEP, ANSWERS = "telle quelle", ("monter", "se coucher", "parole")
GOAL = 0.05  # point par donne, comme les duels
STATE = {}  # herite par fork


class Answer:
    """L'IA porte-parole d'un emballage 8 face au Solo 6 de l'humain : note la premiere fois, et impose une reponse si demande."""

    def __init__(self, human, hands, forced=None):
        self.human, self.hands, self.forced, self.spot = human, hands, forced, None

    def __call__(self, b, seat, mask, action):
        ci, top = b.lie_contract_index[seat], top_contract(b)
        if self.spot is not None or ci == -1 or top is None or (top["type"], top.get("level"), top.get("declarer")) != ("solo", 6, self.human):
            return action
        c = b.contracts[ci]
        if c["type"] != "emballage" or c["level"] != 8 or seat != c["spokesperson"]:
            return action
        parole = next((a for a in mask.nonzero().flatten().tolist() if bid_action_to_dict(a)["action"] == "pass_parole"), None)
        ids = {"monter": ACTION_RAISE if mask[ACTION_RAISE] else None, "se coucher": ACTION_PASS if mask[ACTION_PASS] else None, "parole": parole}
        hand = self.hands[seat]
        cell = "%d-%d" % (min(6, max(2, expert_bot.estimate_tricks(hand, c["suit"]))), min(4, max(1, sum(suit_of(x) == top["suit"] for x in hand))))
        self.spot = seat, cell, [k for k in ANSWERS if ids[k] is not None]
        return action if self.forced is None else ids[self.forced]


def study(hands, dealer, trou, human, draw, bluff):
    """-> (enchere sans reponse imposee, cas ou None). Cas : [case, siege de l'IA, {reponse: points des 4 sieges}]"""
    ai = {s: STATE["net"] for s in range(NUM_PLAYERS) if s != human[0]}

    def run(forced):
        hook = Answer(human[0], hands, forced)
        torch.manual_seed(draw)
        return auction(ai, hands, dealer, trou, human=human, forced=bluff, override=hook), hook.spot

    b, spot = run(None)
    if spot is None:
        return b, None
    played, out = [(b, f.play(b, hands, dealer, human)[0])], {}
    out[KEEP] = played[0][1]
    for answer in spot[2]:
        x, again = run(answer)
        assert again == spot
        pts = next((p for y, p in played if same_auction(x, y)), None)
        if pts is None:
            pts = f.play(x, hands, dealer, human)[0]
            played.append((x, pts))
        out[answer] = pts
    return b, [spot[1], spot[0], out]


def block(seed):
    """-> [(profil, bloc, "honnete" ou "bluff", case, siege IA, siege humain, points de l'humain sans bluff, {reponse: points})]"""
    rng, rows, chances = random.Random(seed), [], collections.Counter()
    source = f.deals(rng)
    item = next(source)
    for _ in range(BLOCK):
        hands, dealer, trou = item
        seat, draw = rng.randrange(NUM_PLAYERS), rng.randrange(2 ** 31)
        for profile in PROFILES:
            human, bluffs = (seat, expert_bot.PROFILES[profile], STATE["net"]), {}
            torch.manual_seed(draw)
            base = auction({s: STATE["net"] for s in range(NUM_PLAYERS) if s != seat}, hands, dealer, trou, human=human, bluffs=bluffs)
            quiet = f.play(base, hands, dealer, human) if profile == PROFILES[0] or seat in bluffs else None
            if profile == PROFILES[0]:
                follow = next_pack(base, quiet[1], dealer)
            _, case = study(hands, dealer, trou, human, draw, None)
            if case is not None:
                rows.append((profile, seed, "honnete", case[0], case[1], seat, None, case[2]))
            if seat in bluffs:
                chances[profile] += 1
                _, case = study(hands, dealer, trou, human, draw, (seat, bluffs[seat][0]))
                if case is not None:
                    rows.append((profile, seed, "bluff", case[0], case[1], seat, quiet[0][seat], case[2]))
        item = source.send(follow)
    return seed, rows, dict(chances)


def gains(row):
    """Points de l'IA qui repond, par reponse, moins sa reponse telle quelle."""
    pts, ai = row[7], row[4]
    return {k: v[ai] - pts[KEEP][ai] for k, v in pts.items()}


def learn(rows, rate, split=False):
    """Meilleure reponse par case a ce taux de bluff ; split : regles separees selon que CE Solo 6 est un bluff (borne irrealiste)."""
    total = collections.defaultdict(lambda: collections.defaultdict(float))
    seen = collections.defaultdict(lambda: collections.defaultdict(float))
    for r in rows:
        w = rate if r[2] == "bluff" else 1.0
        key = (r[3], r[2]) if split else r[3]
        for k, g in gains(r).items():
            total[key][k] += w * g
            seen[key][k] += w
    return {key: max(t, key=lambda k: t[k] / max(1e-9, seen[key][k])) for key, t in total.items()}


def value(row, rule, split=False):
    g = gains(row)
    return g.get(rule.get((row[3], row[2]) if split else row[3], KEEP), 0.0)


def per_deal(sums, blocks):
    """sums {bloc: somme} -> moyenne par donne et par IA (chacune des 3 IA est celle qui repond une fois sur trois), erreur type."""
    xs = [sums.get(x, 0.0) / BLOCK / (NUM_PLAYERS - 1) for x in blocks]
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


def ceiling(rows, blocks):
    """-> {taux: (sait le taux - regle fixe, regle fixe - telle quelle, sait que c'est un bluff - regle fixe)}, chacun (moyenne, erreur type)"""
    out = {}
    folds = [([r for r in rows if r[1] % 2 != k], [r for r in rows if r[1] % 2 == k]) for k in (0, 1)]
    fixed = [learn(train, sum(RATES) / len(RATES)) for train, _ in folds]  # la meilleure regle unique pour des taux inconnus
    for rate in RATES:
        sums = [collections.defaultdict(float) for _ in range(3)]
        for (train, test), base in zip(folds, fixed):
            known, told = learn(train, rate), learn(train, rate or 1.0, True)
            for r in test:
                w = rate if r[2] == "bluff" else 1.0
                if not w:
                    continue
                ref = value(r, base)
                for s, v in zip(sums, (value(r, known) - ref, ref, value(r, told, True) - ref)):
                    s[r[1]] += w * v
        out[rate] = [per_deal(s, blocks) for s in sums]
    return out


def verdict(tables):
    cells = [t[rate][0] for t in tables for rate in RATES]
    if any(m - 1.645 * se > GOAL for m, se in cells):
        return "SUITE"
    return "ARRET" if all(m + 1.645 * se < GOAL for m, se in cells) else "NON TRANCHE"


def report(rows, blocks, chances):
    deals, tables = len(blocks) * BLOCK, []
    for profile in PROFILES:
        mine = [r for r in rows if r[0] == profile]
        print("=== %s (%d donnes) : occasions de bluff %.1f %% des donnes ===" % (profile, deals, 100 * chances[profile] / deals))
        for kind in ("honnete", "bluff"):
            part = [r for r in mine if r[2] == kind]
            print("  Solo 6 %s devant une IA emballee a 8 : %.2f %% des donnes (n %d)" % (kind, 100 * len(part) / deals, len(part)))
            for k in ANSWERS:
                f.line("    %s - telle quelle, points de l'IA" % k, [(r[1], gains(r)[k]) for r in part if k in r[7]])
        lies = [r for r in mine if r[2] == "bluff"]
        f.line("  gain du bluff pour l'humain, IA telle quelle (ces cas)", [(r[1], r[7][KEEP][r[5]] - r[6]) for r in lies])
        table = ceiling(mine, blocks)
        tables.append(table)
        print("  points par donne et par IA ; taux de bluff | sait le taux - regle fixe | regle fixe - telle quelle | sait que c'est un bluff - regle fixe")
        for rate, cells in table.items():
            print("    %3d %%   " % (100 * rate) + "   ".join("%+.4f +-%.4f" % x for x in cells))
        for rate in (0.0, 1.0):
            print("  regle a %3d %% (plis surs - cartes dans sa couleur) : %s" % (100 * rate, ", ".join("%s %s" % x for x in sorted(learn(mine, rate).items()))))
    print("VERDICT : %s (seuil %.2f point par donne)" % (verdict(tables), GOAL))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", help="sans : depart chaud, essai du script")
    p.add_argument("--deals", type=int, default=25000)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--raw")
    p.add_argument("--merge", nargs="+")
    a = p.parse_args()
    parts = []
    if a.merge:
        for path in a.merge:
            with gzip.open(path, "rt", encoding="utf8") as g:
                parts += json.load(g)
    else:
        load_game_ai(a.weights)
        torch.set_grad_enabled(False)
        torch.set_num_threads(1)
        STATE["net"] = load(torch.load(a.state, map_location="cpu")["net"] if a.state else warm_net().state_dict())
        start, seeds = time.time(), [SEED + a.part * 1_000_000 + i for i in range(a.deals // BLOCK)]
        pool = mp.get_context("fork").Pool(a.workers) if a.workers > 1 else None
        for i, x in enumerate(pool.imap(block, seeds) if pool else map(block, seeds), 1):
            parts.append(x)
            if i % 50 == 0:
                print("%d donnes, %.0f s" % (i * BLOCK, time.time() - start), flush=True)
        if a.raw:
            with gzip.open(a.raw, "wt", encoding="utf8") as g:
                json.dump(parts, g)
    blocks = [x[0] for x in parts]
    assert len(set(blocks)) == len(blocks), "donnes en double"
    report([r for x in parts for r in x[1]], blocks, sum((collections.Counter(x[2]) for x in parts), collections.Counter()))
    print("BLUFF_CEILING_DONE")


if __name__ == "__main__":
    main()
