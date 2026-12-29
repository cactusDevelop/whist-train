"""Que doit repondre un proposeur bot a qui on passe la parole ? Mesure seule (cloud). Criteres ecrits avant lancement :
docs/mesures/reponse-passe-parole-20261229.md.

A la premiere parole passee (ou au premier abandon d'un bot qui devient un passe parole, scripts/parole_ab.py), la donne est rejouee avec
CHAQUE reponse possible du proposeur : se coucher, ou monter a chaque niveau. Toutes les regles se comparent ensuite sur les memes donnes.
Totaux par processus et par case (cas, niveau atteint L, niveau a depasser T, plis surs hors longueur d'atout, plis de longueur d'atout).

Usage : python -u scripts/parole_answer.py --minutes 25 --seed 1 --raw reponse_1.json.gz
        python scripts/parole_answer.py --merge reponse_*.json.gz
        python scripts/parole_answer.py --final --merge reponsede_*_1?.json.gz   (docs/mesures/minimum-passe-parole-20261229.md)
"""

import argparse
import collections
import copy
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
from engine.bidding import ACTION_PASS, ACTION_PASS_PAROLE, Bidding
from engine.cards import NUM_PLAYERS
from engine.trou import detect_trou
from engine.whisted import deal_whisted, gather_played, is_jeu_blanc
from scripts import parole_ab as ab
from scripts.expert_bid_ab import load_game_ai
from scripts.raise_on_top_ab import points

SEED = 3_100_000_000  # jamais vues
PASS = 0
NATURAL = -1  # le joueur simule repond selon son profil
NEW, SAID, PLAYER, TO_PLAYER = "abandon d'un bot", "parole d'un bot", "parole d'un joueur", "abandon d'un bot, proposeur joueur"
FIELDS = ("n", "emballeur", "proposeur", "adversaire joueur", "n adversaire joueur", "repris", "reussi")


def answers(level, sure, long, rule):
    """Plis de l'equipe selon la regle ; niveau atteint - 5 = plis montres par l'emballeur (8 = 3 plis, 11 = 6 plis)."""
    return {"3 plis": sure + long + 3,
            "3 plis, 2 des 9 en main": sure + long + (2 if sure + long >= 9 else 3),
            "niveau": sure + long + level - 5,
            "niveau, longueur comptee 1 de moins": sure + max(0, long - 1) + level - 5,
            "niveau, sans la longueur": sure + level - 5}[rule]


RULES = ("3 plis", "3 plis, 2 des 9 en main", "niveau", "niveau, longueur comptee 1 de moins", "niveau, sans la longueur")
# Meme calcul que « niveau », mais n'annoncer que le plus petit niveau qui passe devant ; valeur = plis manquants toleres.
MINIMUM = {"niveau, au minimum": 0, "niveau, au minimum, 1 pli manquant": 1}


def respond(rule, cell):
    """-> PASS ou le niveau annonce. `rule` : un nom de RULES, ou un tableau {case: reponse}."""
    _, level, target, sure, long = cell
    if isinstance(rule, dict):
        return rule.get(cell[1:], respond("niveau", cell))
    if rule in MINIMUM:
        return target if answers(level, sure, long, "niveau") >= target - MINIMUM[rule] else PASS
    team = min(13, answers(level, sure, long, rule))
    return team if team >= target else PASS


def finish(b, hands, human, pair, answer):
    """Mene l'enchere a son terme ; le proposeur repond `answer` (NATURAL : selon son profil)."""
    while not b.finished:
        seat = b.turn
        c = b.contracts[b.lie_contract_index[seat]] if b.lie_contract_index[seat] != -1 else None
        if answer != NATURAL and seat == pair[1] and c is not None and c.get("parole_pending"):
            choice, answer = ACTION_PASS if answer == PASS else expert_bot._raise(b, seat, c, answer), NATURAL
        else:
            choice = ab.decide(b, seat, hands[seat], human)
        if not expert_bot.apply_choice(b, seat, choice):
            raise AssertionError("enchere illegale %r siege %d" % (choice, seat))
    return b


def first_parole(hands, dealer, trou, human):
    """-> (enchere finie, enchere au moment ou le proposeur doit repondre ou None, cas, (emballeur, proposeur))"""
    b, found = Bidding(dealer), (None, None, None)
    if trou is not None:
        b.seed_trou(trou, expert_bot.trou_speakers(trou, hands))
    while not b.finished:
        seat = b.turn
        choice = ab.decide(b, seat, hands[seat], human)
        if found[0] is None and (choice == ACTION_PASS_PAROLE or seat != human and ab.folds(b, seat, choice)):
            pair = seat, b.contracts[b.lie_contract_index[seat]]["declarer"]
            kind = (TO_PLAYER if pair[1] == human else NEW) if choice == ACTION_PASS else PLAYER if seat == human else SAID
            if kind == SAID and pair[1] == human:
                kind = None  # rien ne change : le bot passe deja la parole au joueur
            after = copy.deepcopy(b)
            if not expert_bot.apply_choice(after, seat, ACTION_PASS_PAROLE):
                raise AssertionError("passe parole refuse")
            while not after.finished and after.turn != pair[1]:  # d'autres peuvent parler avant le proposeur
                if not expert_bot.apply_choice(after, after.turn, ab.decide(after, after.turn, hands[after.turn], human)):
                    raise AssertionError("enchere illegale")
            if after.finished or not after.contracts[after.lie_contract_index[pair[1]]]["parole_pending"]:
                raise AssertionError("la parole ne revient pas au proposeur")
            found = after, kind, pair
        if not expert_bot.apply_choice(b, seat, choice):
            raise AssertionError("enchere illegale %r siege %d" % (choice, seat))
    return (b, *found)


def cell_of(after, kind, pair, hands):
    c, hand = after.contracts[after.lie_contract_index[pair[1]]], hands[pair[1]]
    ranks = expert_bot._ranks(hand, c["suit"])
    trumps = expert_bot.trump_tricks(ranks)
    long = trumps - sum(1 for r, guard in ((expert_bot.ACE, 1), (expert_bot.KING, 2), (expert_bot.QUEEN, 3), (expert_bot.JACK, 4))
                        if r in ranks and len(ranks) >= guard)
    return kind, c["level"], expert_bot._raise_target(after, c), expert_bot.estimate_tricks(hand, c["suit"]) - long, long


def chunk(args):
    seed, deadline = args
    torch.set_num_threads(1)
    rng, pack, deals = random.Random(seed), None, 0
    cells = collections.defaultdict(lambda: [0.0] * len(FIELDS))
    while time.time() < deadline:
        dealer = rng.randrange(NUM_PLAYERS)
        hands = deal_whisted(pack, dealer, rng)
        pack = None
        if is_jeu_blanc(hands):
            continue
        b = ab.auction(hands, dealer, detect_trou(hands), None)[0]
        if b.general_pass:
            continue
        pack = gather_played(points(b, hands, dealer)[1], dealer)
        for _ in range(ab.DEALS_PER_PACK):
            dealer = rng.randrange(NUM_PLAYERS)
            hands = deal_whisted(pack, dealer, rng)
            if is_jeu_blanc(hands):
                continue
            deals += 1
            human = rng.randrange(NUM_PLAYERS) if rng.random() < 0.7 else None
            ref_b, after, kind, pair = first_parole(hands, dealer, detect_trou(hands), human)
            if kind is None:
                continue
            cell = cell_of(after, kind, pair, hands)
            if cell[2] > 13:
                continue
            ref = points(ref_b, hands, dealer)[0]
            for answer in (NATURAL, PASS) if kind == TO_PLAYER else (PASS, *range(cell[2], 14)):
                b = finish(copy.deepcopy(after), hands, human, pair, answer)
                pts, won = points(b, hands, dealer)[0], ab.won_by(b, pair)
                against = human is not None and human not in pair
                for i, x in enumerate((1, pts[pair[0]] - ref[pair[0]], pts[pair[1]] - ref[pair[1]], pts[human] - ref[human] if against else 0, against,
                                       won, won and pts[pair[0]] > 0)):
                    cells[cell + (answer,)][i] += x
    return {"seed": seed, "deals": deals, "cells": [[*k, *v] for k, v in cells.items()]}


def table_of(parts, kinds):
    """Meilleure reponse par case ; cases de moins de 200 cas : regle « niveau »."""
    total = collections.defaultdict(lambda: [0.0, 0.0])
    for p in parts:
        for k, v in p["cells"].items():
            if k[0] in kinds:
                total[k[1:]][0] += v[0]
                total[k[1:]][1] += v[1] + v[2]
    best = {}
    for k, (n, gain) in total.items():
        if n >= 200 and (k[:4] not in best or gain / n > best[k[:4]][0]):
            best[k[:4]] = gain / n, k[4]
    return {k: v[1] for k, v in best.items()}


def totals(part, kinds, rule, keep=lambda cell: True):
    out = [0.0] * len(FIELDS)
    for k, v in part["cells"].items():
        cell = k[:5]
        if cell[0] in kinds and keep(cell) and k[5] == (rule if isinstance(rule, int) else respond(rule, cell)):
            out = [x + y for x, y in zip(out, v)]
    return out


def gain(parts, kinds, rule, minus=None, keep=lambda cell: True, columns=(1, 2), per=0):
    """Points par cas (paire par defaut), moins ceux de `minus` ; erreur type entre processus. -> moyenne, erreur type, nombre de cas"""
    rows = []
    for p in parts:
        a = totals(p, kinds, rule, keep)
        o = totals(p, kinds, minus, keep) if minus is not None else [0.0] * len(FIELDS)
        rows.append((a[per], sum(a[c] - o[c] for c in columns)))
    n = sum(r[0] for r in rows)
    if not n:
        return 0.0, 0.0, 0
    mean, g = sum(r[1] for r in rows) / n, len(rows)
    return mean, math.sqrt(sum((y - mean * x) ** 2 for x, y in rows) * g / (g - 1)) / n if g > 1 else 0.0, int(n)


def show(label, x):
    print("  %-58s %+8.3f +-%.3f  [%+.3f ; %+.3f]  (n %d)" % (label, x[0], x[1], x[0] - 1.645 * x[1], x[0] + 1.645 * x[1], x[2]))


def load(raw):
    return [{"part": (p["seed"] - SEED) // 1_000_000, "deals": p["deals"], "cells": {tuple(c[:6]): c[6:] for c in p["cells"]}} for p in raw]


def report(parts):
    choice, judged = ([p for p in parts if p["part"] % 2 == k] for k in (1, 0))
    print("%d donnes" % sum(p["deals"] for p in parts))
    if not choice or not judged:
        print("une seule moitie : pas de verdict")
        choice = judged = parts
    bots = (NEW, SAID)
    best = max(RULES, key=lambda r: gain(choice, bots, r)[0])
    table = table_of(choice, bots)
    for title, kinds in (("proposeur bot, parole passee par un bot", bots), ("  dont abandons", (NEW,)), ("  dont paroles deja passees", (SAID,)),
                         ("proposeur bot, parole passee par un joueur simule", (PLAYER,))):
        print("=== %s (points de la paire par cas, contre aujourd'hui) ===" % title)
        for name, rule in [(r, r) for r in RULES] + [("tableau appris (parts impaires)", table)]:
            show(name + ", choix", gain(choice, kinds, rule))
            show(name + ", jugement", gain(judged, kinds, rule))
    print("=== meilleure regle simple au choix : %s ; jugement ===" % best)
    show("moins « 3 plis »", gain(judged, bots, best, "3 plis"))
    show("tableau moins la meilleure regle", gain(judged, bots, table, best))
    for low, high in ((0, 5), (6, 6), (7, 7), (8, 8), (9, 13)):
        show("main du proposeur, %d a %d plis" % (low, high), gain(judged, bots, best, keep=lambda c: low <= c[3] + c[4] <= high))
    show("joueur adverse, par cas ou il y en a un", gain(judged, bots, best, columns=(3,), per=4))
    t = [sum(x) for x in zip(*(totals(p, bots, best) for p in judged))]
    print("  repris %.1f %%, reussi %.1f %% de ces fois" % (100 * t[5] / max(1, t[0]), 100 * t[6] / max(1, t[5])))
    print("=== abandon d'un bot, proposeur joueur simule (toutes les parts) ===")
    natural, never = (gain(parts, (TO_PLAYER,), a) for a in (NATURAL, PASS))
    show("il repond selon son profil", natural)
    show("il se couche toujours", never)
    for share in (0.3, 0.5):
        print("  il suit son profil %d %% du temps, se couche sinon : %+.3f" % (100 * share, share * natural[0] + (1 - share) * never[0]))
    print("=== tableau : L, T, plis surs, plis de longueur -> reponse (regle choisie) ===")
    for k in sorted(table):
        print("  %d %d %d+%d -> %s (%s)" % (*k, table[k] or "couche", respond(best, (NEW, *k)) or "couche"))


def final(parts):
    """Regles fixees d'avance, donnes neuves : toutes les parts jugent."""
    bots = (NEW, SAID)
    print("%d donnes" % sum(p["deals"] for p in parts))
    for rule in ("niveau", *MINIMUM):
        print("=== %s ===" % rule)
        show("parole passee par un bot", gain(parts, bots, rule))
        if rule != "niveau":
            show("  moins « niveau »", gain(parts, bots, rule, "niveau"))
        show("parole passee par le joueur simule", gain(parts, (PLAYER,), rule))
        show("main du proposeur, 9 a 13 plis", gain(parts, bots, rule, keep=lambda c: c[3] + c[4] >= 9))
        show("joueur adverse, par cas ou il y en a un", gain(parts, bots, rule, columns=(3,), per=4))
        t = [sum(x) for x in zip(*(totals(p, bots, rule) for p in parts))]
        print("  repris %.1f %%, reussi %.1f %% de ces fois" % (100 * t[5] / max(1, t[0]), 100 * t[6] / max(1, t[5])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=25)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--seed", type=int, default=1, help="numero de part")
    p.add_argument("--human", default="joueur_1027", help="profil du joueur simule (expert_bot.PROFILES)")
    p.add_argument("--raw")
    p.add_argument("--merge", nargs="+")
    p.add_argument("--final", action="store_true", help="avec --merge : juge « niveau » et la montee au minimum")
    a = p.parse_args()
    if a.merge:
        raw = []
        for path in a.merge:
            with gzip.open(path, "rt", encoding="utf8") as f:
                raw += json.load(f)
        assert len({x["seed"] for x in raw}) == len(raw), "donnes en double"
        return (final if a.final else report)(load(raw))
    ab.HUMAN = expert_bot.PROFILES[a.human]  # avant le fork
    load_game_ai(a.weights)
    deadline = time.time() + 60 * a.minutes
    with mp.get_context("fork").Pool(a.workers) as pool:
        raw = pool.map(chunk, [(SEED + a.seed * 1_000_000 + i, deadline) for i in range(a.workers)])
    if a.raw:
        with gzip.open(a.raw, "wt", encoding="utf8") as f:
            json.dump(raw, f)
    report(load(raw))
    print("PAROLE_ANSWER_DONE")


if __name__ == "__main__":
    main()
