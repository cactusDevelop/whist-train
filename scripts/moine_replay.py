"""Rejeu de deux donnes de Grande Misere imposee (declarant siege 2), GATES-signalements.md 2026-12-02, G1.

Question : les defenseurs bots (sieges 1 et 3) ont-ils rate un coup qui fait prendre un pli au declarant ?
Cartes seulement (aucune donnee de rapport). Pour chaque decision, jusqu'au premier pli du declarant :
  - carte jouee, carte d'ExpertBot sur la meme position ;
  - cartes ouvertes : cartes qui FORCENT la chute contre la meilleure defense du declarant (omniscient : borne) ;
  - monde tires : part des mains cachees compatibles (renonces, aucun as au declarant : donne truquee du boss)
    ou la chute reste forcee apres chaque carte -> ce qu'un defenseur honnete pouvait savoir ;
  - suite ExpertBot aux 4 sieges apres chaque carte : le declarant chute-t-il ?
Plus : donne entiere ExpertBot aux 4 sieges. Le solveur C est verifie d'abord contre une recherche naive.

Usage (cloud) : python -u scripts/moine_replay.py
"""

import copy
import ctypes
import math
import multiprocessing as mp
import os
import random
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, ".")

from agents import expert_bot
from engine.cards import legal_plays, rank_of, suit_of, trick_winner
from engine.misere import new_misere_deal

SUITS = {"H": 0, "D": 1, "C": 2, "S": 3}
SYMBOL = "♥♦♣♠"
RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
DECL = 2
NODE_LIMIT = 30_000_000
WORLDS = 200
SECONDS = 25.0  # par decision

# (nom, mains restantes par siege, cartes jouees "siege:carte" dans l'ordre)
DEALS = [
    ("donne A (finie, 0 pli)", ["", "", "", ""],
     "0:AH 1:3H 2:6H 3:QH 0:8H 1:10H 2:2H 3:JH 3:2S 0:AS 1:5S 2:KS 0:4C 1:2C 2:QS 3:7C 3:4H 0:10S 1:KH 2:JD "
     "1:3D 2:2D 3:AD 0:KD 3:9S 0:8S 1:JS 2:7S 1:9D 2:7D 3:QD 0:10D 3:3C 0:9C 1:6C 2:4D 0:6D 1:AC 2:5D 3:9H "
     "0:8D 1:QC 2:3S 3:7H 0:JC 1:8C 2:4S 3:5C 0:KC 1:10C 2:6S 3:5H"),
    ("donne B (en cours, 2 plis)",
     ["5H 10S KH JD 3D 4D AS", "9H 8D QH 8H 10H KD 8S", "5S KS JS 7S 9D 7D", "5C 10C 4C 7C 10D 9C"],
     "1:2H 2:7H 3:4H 0:AH 0:2D 1:5D 2:6D 3:QD 3:2C 0:AC 1:QC 2:JC 0:3H 1:6H 2:JH 3:KC 2:2S 3:QS 0:6S 1:9S "
     "3:3C 0:6C 1:AD 2:8C 2:3S 3:4S"),
]


def card(t):
    return SUITS[t[-1]] * 13 + RANKS.index(t[:-1])


def name(c):
    return RANKS[rank_of(c)] + SYMBOL[suit_of(c)]


def names(cs):
    return " ".join(name(c) for c in sorted(cs)) or "-"


LIB = None


def load_lib():
    global LIB
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "misere_dd.c")
    so = os.path.join(tempfile.mkdtemp(), "misere_dd.so")
    subprocess.run(["gcc", "-O2", "-Wall", "-shared", "-fPIC", src, "-o", so], check=True)
    LIB = ctypes.CDLL(so)
    LIB.misere_falls.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                 ctypes.POINTER(ctypes.c_int), ctypes.c_longlong]


def falls(hands, trick, leader, decl=DECL):
    h = (ctypes.c_uint64 * 4)(*[sum(1 << c for c in x) for x in hands])
    t = (ctypes.c_int * 4)(*([c for _s, c in trick] + [0] * (4 - len(trick))))
    return LIB.misere_falls(h, decl, leader, len(trick), t, NODE_LIMIT)


def falls_after(hands, trick, seat, c):
    hs = [[x for x in h if x != c] if s == seat else h for s, h in enumerate(hands)]
    t = trick + [(seat, c)]
    return falls(hs, t, t[0][0])


def naive(hands, trick, leader, decl):
    if len(trick) == 4:
        w = trick_winner(trick, None)
        return 1 if w == decl else naive(hands, [], w, decl)
    if not any(hands):
        return 0
    seat = (leader + len(trick)) % 4
    res = []
    for c in legal_plays(hands[seat], suit_of(trick[0][1]) if trick else None):
        hs = [[x for x in h if x != c] if s == seat else h for s, h in enumerate(hands)]
        res.append(naive(hs, trick + [(seat, c)], leader, decl))
        if res[-1] == (0 if seat == decl else 1):
            break
    return min(res) if seat == decl else max(res)


def self_check(n=600):
    rng = random.Random(1)
    ones = 0
    for i in range(n):
        k = rng.choice([2, 3, 4])
        deck = rng.sample(range(52), 4 * k) if i % 2 else rng.sample([s * 13 + r for s in range(3) for r in range(6)], 4 * k)
        hands = [deck[j * k:(j + 1) * k] for j in range(4)]
        decl, leader, trick = rng.randrange(4), rng.randrange(4), []
        for j in range(rng.randrange(4)):
            s = (leader + j) % 4
            c = rng.choice(legal_plays(hands[s], suit_of(trick[0][1]) if trick else None))
            hands[s].remove(c)
            trick.append((s, c))
        a, b = falls(hands, trick, leader, decl), naive(hands, trick, leader, decl)
        if a != b:
            raise SystemExit("SOLVEUR FAUX : %r" % ((hands, trick, leader, decl, a, b),))
        ones += b
    print("solveur = recherche naive sur %d positions (%d chutes)" % (n, ones))


def start(deal):
    _n, rest, plays = deal
    plays = [(int(p[0]), card(p[2:])) for p in plays.split()]
    hands = [[card(t) for t in r.split()] for r in rest]
    for s, c in plays:
        hands[s].append(c)
    assert sorted(c for h in hands for c in h) == list(range(52)) and all(len(h) == 13 for h in hands)
    return [sorted(h) for h in hands], plays


def expert_to_end(game):
    while not game.done and not game.tricks_won[DECL]:
        game.step(game.turn, expert_bot.choose_card(game, game.turn))
    return int(game.tricks_won[DECL] > 0)


def sample_world(game, seat, rng):
    """Mains cachees compatibles avec ce que `seat` a vu ; None si le tirage glouton bloque."""
    v = expert_bot.PublicView(game, seat)
    void = [list(x) for x in v.void]
    if game.current_trick:
        led = suit_of(game.current_trick[0][1])
        for s, c in game.current_trick[1:]:
            if suit_of(c) != led:
                void[s][led] = True
    trick = {c for _s, c in game.current_trick}
    cap = {s: len(game.hands[s]) for s in range(4) if s != seat}
    out = {s: [] for s in cap}
    ok = {c: [s for s in cap if not void[s][suit_of(c)] and not (s == DECL and rank_of(c) == 12)]
          for c in v.unseen if c not in trick}
    cards = list(ok)
    rng.shuffle(cards)
    cards.sort(key=lambda c: len(ok[c]))
    for c in cards:
        w = [cap[s] - len(out[s]) for s in ok[c]]
        if sum(w) <= 0:
            return None
        out[rng.choices(ok[c], w)[0]].append(c)
    return [list(game.hands[seat]) if s == seat else out[s] for s in range(4)]


def analyse(args):
    di, idx = args
    hands, plays = start(DEALS[di])
    game = new_misere_deal(hands, [DECL], "grande", plays[0][0])
    for s, c in plays[:idx]:
        game.step(s, c)
    seat, played = plays[idx]
    assert game.turn == seat
    trick = list(game.current_trick)
    legal = sorted(c for c, ok in enumerate(game.legal_action_mask(seat)) if ok)
    expert = expert_bot.choose_card(game, seat)
    forced = {c: falls_after(game.hands, trick, seat, c) for c in legal}
    cont = {}
    for c in legal:
        g = copy.deepcopy(game)
        g.step(seat, c)
        cont[c] = expert_to_end(g)
    rows = []
    if seat != DECL and len(legal) > 1:
        rng = random.Random(1000 * di + idx)
        t0, tries = time.time(), 0
        while len(rows) < WORLDS and time.time() - t0 < SECONDS and tries < 50 * WORLDS:
            tries += 1
            w = sample_world(game, seat, rng)
            if w is None:
                continue
            r = [falls_after(w, trick, seat, c) for c in legal]
            if -1 not in r:
                rows.append(r)
    return {"deal": di, "idx": idx, "seat": seat, "played": played, "expert": expert, "legal": legal, "trick": trick,
            "hand": sorted(game.hands[seat]), "forced": forced, "cont": cont, "rows": rows}


def paired(rows, a, b):
    d = [r[a] - r[b] for r in rows]
    m = sum(d) / len(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1) / len(d))
    return m, se


def main():
    load_lib()
    self_check()
    jobs = []
    for di, deal in enumerate(DEALS):
        hands, plays = start(deal)
        print("\n%s" % deal[0])
        for s in range(4):
            print("  S%d %s" % (s, names(hands[s])))
        leader = plays[0][0]
        print("  cartes ouvertes au depart : chute %s" % {1: "FORCEE", 0: "non forcee", -1: "?"}[falls(hands, [], leader)])
        g = new_misere_deal(hands, [DECL], "grande", leader)
        fell = expert_to_end(g)
        print("  ExpertBot aux 4 sieges : le declarant %s (%d plis joues)" % ("CHUTE" if fell else "reussit", g.trick_count))
        g = new_misere_deal(hands, [DECL], "grande", leader)
        for i, (s, c) in enumerate(plays):
            if g.tricks_won[DECL]:
                break
            jobs.append((di, i))
            g.step(s, c)
    with mp.get_context("fork").Pool(4) as pool:
        res = pool.map(analyse, jobs, chunksize=1)
    for di, deal in enumerate(DEALS):
        print("\n=== %s ===" % deal[0])
        for r in (x for x in res if x["deal"] == di):
            print("pli %d S%d%s pli en cours [%s] main [%s]" % (r["idx"] // 4 + 1, r["seat"], " DECL" if r["seat"] == DECL else "",
                  " ".join("%d:%s" % (s, name(c)) for s, c in r["trick"]), names(r["hand"])))
            print("   joue %s | ExpertBot %s%s" % (name(r["played"]), name(r["expert"]), "" if r["played"] == r["expert"] else "  (DIFFERENT)"))
            print("   cartes ouvertes, chute forcee apres : %s%s" % (
                names(c for c, v in r["forced"].items() if v == 1),
                " ; ? : " + names(c for c, v in r["forced"].items() if v == -1) if -1 in r["forced"].values() else ""))
            print("   suite ExpertBot, chute apres : %s" % names(c for c, v in r["cont"].items() if v))
            if r["rows"]:
                n, legal = len(r["rows"]), r["legal"]
                rate = [sum(x[i] for x in r["rows"]) / n for i in range(len(legal))]
                ip, b = legal.index(r["played"]), max(range(len(legal)), key=lambda i: rate[i])
                m, se = paired(r["rows"], b, ip)
                print("   %d mondes : %s" % (n, "  ".join("%s %.0f%%" % (name(c), 100 * rate[i]) for i, c in enumerate(legal))))
                print("   meilleure %s - jouee = %+.1f pts (se %.1f)%s" % (name(legal[b]), 100 * m, 100 * se,
                      "  <-- ECART" if m > 0.05 and m > 3 * se else ""))
    print("MOINE_REPLAY_DONE")


if __name__ == "__main__":
    main()
