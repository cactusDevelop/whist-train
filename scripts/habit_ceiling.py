"""Connaitre les habitudes d'annonce d'un joueur : combien de points au mieux ? Mesure seule, sans entrainement. Criteres ecrits avant
lancement : docs/mesures/plafond-habitudes-20261229.md.

Table : un joueur simule (une habitude parmi HABITS), l'IA etudiee, 2 IA telles quelles. A chaque decision l'IA etudiee note ses annonces
sur des mains cachees simulees (scripts/bid_margin.py), deux fois :
  sait   : les mains et la suite de l'enchere suivent la vraie habitude du joueur (jamais ses cartes) ;
  ignore : l'habitude est inconnue, toutes egalement probables au depart ; ses annonces de la donne la precisent.
Chacune change au plus une annonce par donne (la premiere qui depasse C erreurs types). Si les deux choix different, ils sont compares sur
des mains neuves, qui n'ont servi a aucun choix (« neuf »), et sur la vraie donne (« reel »).

Usage : python -u scripts/habit_ceiling.py --state a.pt --minutes 120 --part 1 --raw habitudes_1.json.gz
        python scripts/habit_ceiling.py --merge habitudes_*.json.gz
"""

import argparse
import collections
import functools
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
from engine.bidding import Bidding
from engine.cards import NUM_PLAYERS
from scripts import bid_margin as m
from scripts.expert_bid_ab import load_game_ai
from scripts.free_bid_table import clustered, line
from scripts.train_free_bid import auction, deals, load, next_pack, same_auction, warm_net

SEED = 2_700_000_000  # jamais vues
BLOCK = 45
C = 1.5  # seuil retenu par la mesure 3
GOAL = 0.05
Z_ALL, Z_HABIT = 1.645, 2.54  # 9 habitudes regardees : seuil plus severe pour chacune (5 % / 9)
BASE = expert_bot.PROFILES["joueur_1027"]
LOOSE_MISERE = {"MISERE_SLACK_MAX": {k: v + 1 for k, v in expert_bot.MISERE_SLACK_MAX.items()},
                "_misere_kinds_cached": functools.lru_cache(maxsize=65536)(expert_bot._misere_kinds_cached.__wrapped__)}
HABITS = {name: {**BASE, **change} for name, change in {
    "reference": {},
    "propose leger": {"PROPOSE_MIN": 4, "PROPOSE_TRUMP_HONOUR_TRICKS": 0},
    "propose peu": {"PROPOSE_MIN": 7},
    "emballe facilement": {"EMBALLER_MIN": 2, "EMBALLER_LONG_TRUMPS": 0, "EMBALLER_SHORT_TRUMPS": 0},
    "emballe rarement": {"EMBALLER_MIN": 6},
    "part seul trop tot": {"PROPOSE_MIN": 5, "SOLO_MIN": 5, "SOLO_MARGIN": -1},
    "monte trop": {"RAISE_MARGIN": -2},
    "se couche vite": {"RAISE_MARGIN": 3},
    "miseres souvent": LOOSE_MISERE,
}.items()}
NAMES = tuple(HABITS)
PLACES = ("partenaire", "proposition en attente", "autre")
STATE = m.STATE  # herite par fork


class Player:
    """Joueur a regles : une habitude connue (choose), ou plusieurs possibles (fits)."""

    def __init__(self, *names):
        self.names = names

    def choose(self, b, seat, hand):
        expert_bot.set_bid_params(HABITS[self.names[0]])
        try:
            return expert_bot.choose_bid(b, seat, hand)
        finally:
            expert_bot.set_bid_params({})

    def fits(self, seat, hands, log):
        """Pour chaque main : par habitude, chance d'avoir annonce ce qu'on a entendu (SLIP par annonce differente)."""
        out = [[1.0] * len(self.names) for _ in hands]
        heard = [(before, choice, {}) for before, who, choice, _, _ in log if who == seat]
        legal = expert_bot.legal_action_ids_with_hand
        try:
            for j, name in enumerate(self.names):
                expert_bot.set_bid_params(HABITS[name])
                for before, choice, known in heard:  # annonces permises : les memes pour toutes les habitudes, calculees une fois par main
                    for i, h in enumerate(hands):
                        def once(*args):
                            if i not in known:
                                known[i] = legal(*args)
                            return known[i]
                        expert_bot.legal_action_ids_with_hand = once
                        if expert_bot.choose_bid(before, seat, h) != choice:
                            out[i][j] *= m.SLIP
        finally:
            expert_bot.legal_action_ids_with_hand = legal
            expert_bot.set_bid_params({})
        return out


def simulate(entry, log, actions, hands, dealer, nets, human, player, rng):
    """-> {annonce: ecarts simules avec la premiere de `actions`}, nombre de mondes differents"""
    before, seat = entry[:2]
    worlds, _, _ = m.imagine(hands[seat], seat, log, {**nets, human: player}, rng, STATE["tries"], STATE["keep"])
    gains = {a: [] for a in actions[1:]}
    for w in worlds:
        habit = rng.choices(player.names, player.fits(human, [w[human]], log)[0])[0]
        table, seed, played = {**nets, human: Player(habit)}, rng.randrange(2 ** 31), []
        for a in actions:
            b = m.deviate(before, seat, a, w, table, seed)
            twin = next((v for x, v in played if same_auction(x, b)), None)
            played.append((b, m.points(b, w, dealer)[0][seat] if twin is None else twin))
        for a, (_, v) in zip(actions[1:], played[1:]):
            gains[a].append(v - played[0][1])
    return gains, len({str(w) for w in worlds})


def pick(gains, different):
    """Meilleure annonce si elle depasse celle tiree de plus de C erreurs types, sinon None."""
    best = None
    for a, d in gains.items():
        mean = sum(d) / len(d)
        se = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / different)
        if mean > 0 and (best is None or mean > best[1]):
            best = a, mean, se
    return best[0] if best and best[1] > C * best[2] else None


def place(b, seat, human):
    ci = b.lie_contract_index[seat]
    if ci != -1 and human in (b.contracts[ci].get("declarer"), b.contracts[ci].get("partner")):
        return 0
    return 1 if human in b.pending_proposals.values() else 2


def study(log, hands, dealer, nets, seat, human, habit, b, pts, draw):
    """-> [neuf : sait - ignore, reel : sait - ignore, reel : sait - telle quelle, reel : ignore - telle quelle, place]"""
    known, crowd, chosen = Player(habit), Player(*NAMES), {}
    for i, entry in enumerate(log):
        if entry[1] != seat or len(chosen) == 2:
            continue
        action, probs = entry[3], entry[4]
        others = [a for a in probs.argsort(descending=True).tolist() if probs[a] > 0][:m.TOP]
        others = [a for a in others if a != action]
        if not others:
            continue
        for arm, player in (("sait", known), ("ignore", crowd)):
            if arm not in chosen:
                a = pick(*simulate(entry, log[:i], [action] + others, hands, dealer, nets, human, player, random.Random(draw + i)))
                if a is not None:
                    chosen[arm] = i, a

    def real(arm):
        if arm not in chosen:
            return 0.0
        i, a = chosen[arm]
        x = m.deviate(log[i][0], seat, a, hands, nets, draw + i)
        return 0.0 if same_auction(x, b) else m.points(x, hands, dealer)[0][seat] - pts[seat]

    def fresh(arm):
        if arm not in chosen:
            return 0.0
        i, a = chosen[arm]
        d = simulate(log[i], log[:i], [log[i][3], a], hands, dealer, nets, human, known, random.Random(draw + i + 1_000_003))[0][a]
        return sum(d) / len(d)

    if chosen.get("sait") == chosen.get("ignore"):
        gain = real("sait")
        return [0.0, 0.0, gain, gain, None]
    know, guess, first = real("sait"), real("ignore"), min(x[0] for x in chosen.values())
    return [fresh("sait") - fresh("ignore"), know - guess, know, guess, place(log[first][0], seat, human)]


def block(seed):
    """-> [(bloc, habitude, neuf, reel, sait, ignore, place)]"""
    rng, rows = random.Random(seed), []
    source, net = deals(rng), STATE["net"]
    item = next(source)
    for k in range(BLOCK):
        hands, dealer, trou = item
        seat, human = rng.sample(range(NUM_PLAYERS), 2)
        draw, habit = rng.randrange(2 ** 31), NAMES[k % len(NAMES)]
        nets = {s: net for s in range(NUM_PLAYERS)}
        torch.manual_seed(draw)
        if trou is not None:  # donnes a Trou non etudiees : comptees 0
            b = auction(nets, hands, dealer, trou)
            pts, game = m.points(b, hands, dealer)
            rows.append((seed, habit, 0.0, 0.0, 0.0, 0.0, None))
        else:
            nets[human], log = Player(habit), []
            b = m.finish(Bidding(dealer), hands, nets, log)
            pts, game = m.points(b, hands, dealer)
            rows.append((seed, habit, *study(log, hands, dealer, nets, seat, human, habit, b, pts, draw)))
        item = source.send(next_pack(b, game, dealer))
    return rows


def verdict(rows):
    def bounds(part, column, z):
        _, mean, se = clustered([(None, r[0], r[column]) for r in part])
        return mean - z * se, mean + z * se
    habits = [n for n in NAMES if bounds([r for r in rows if r[1] == n], 2, Z_HABIT)[0] > GOAL]
    low, high = bounds(rows, 2, Z_ALL)
    if bounds(rows, 4, 2.0)[0] <= 0:
        return "NON CONCLUANT (la simulation ne fait pas gagner l'IA)", habits
    if low > GOAL or habits:
        return "SUITE" if bounds(rows, 3, Z_ALL)[1] > GOAL else "NON TRANCHE", habits
    return "ARRET" if high < GOAL else "NON TRANCHE", habits


def report(rows):
    print("%d donnes ; choix differents sur %.1f %%" % (len(rows), 100 * sum(r[6] is not None for r in rows) / len(rows)))
    for label, column in (("sait - ignore, mains neuves", 2), ("sait - ignore, vraie donne", 3), ("controle : sait - telle quelle, vraie donne", 4),
                          ("controle : ignore - telle quelle, vraie donne", 5)):
        line(label, [(r[0], r[column]) for r in rows])
    print("--- par habitude, sait - ignore, mains neuves ---")
    for name in NAMES:
        line(name, [(r[0], r[2]) for r in rows if r[1] == name])
    print("--- part de l'ecart par donne selon le lien avec le joueur au premier choix different ---")
    for i, name in enumerate(PLACES):
        line(name, [(r[0], r[2] * (r[6] == i)) for r in rows])
    result, habits = verdict(rows)
    print("VERDICT : %s ; habitudes au-dessus du seuil : %s" % (result, ", ".join(habits) or "aucune"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", help="sans : depart chaud, essai du script")
    p.add_argument("--minutes", type=float, default=60, help="plus aucun bloc commence apres")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--tries", type=int, default=240)
    p.add_argument("--keep", type=int, default=32)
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
        assert len({r[0] for r in rows}) * BLOCK == len(rows), "donnes en double"
        return report(rows)
    start = time.time()
    load_game_ai(a.weights)
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    STATE.update(net=load(torch.load(a.state, map_location="cpu")["net"] if a.state else warm_net().state_dict()), tries=a.tries, keep=a.keep)
    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers) as pool:
        STATE["shapes"] = m.shape_ratio(sum(pool.map(m.shape_block, [m.SEED + 900_000_000 + i for i in range(8)]), collections.Counter()))
    first = SEED + a.part * 1_000_000
    with ctx.Pool(a.workers) as pool:
        for i in range(0, 1_000_000, 2 * a.workers):
            if time.time() - start > 60 * a.minutes:
                break
            for part in pool.imap(block, range(first + i, first + i + 2 * a.workers)):
                rows += part
            print("%d donnes, %.0f s" % (len(rows), time.time() - start), flush=True)
    if a.raw:
        with gzip.open(a.raw, "wt", encoding="utf8") as f:
            json.dump(rows, f)
    report(rows)
    print("HABIT_CEILING_DONE")


if __name__ == "__main__":
    main()
