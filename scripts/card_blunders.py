"""Banc de fautes grossieres du jeu de la carte. Mesure seule, sans entrainement. Criteres : docs/mesures/banc-fautes-20261231.md.

Une decision par donne et par camp. Mondes tires selon les renonces ET les annonces entendues (poids de scripts/bid_margin.py::likelihoods).
Chaque carte legale est notee par la reussite du contrat vue du camp, avec deux suites : cartes du jeu, puis ExpertBot (ou, la ou le jeu
est deja ExpertBot, ExpertBot avec SLIP_SUITE de cartes au hasard). Une faute doit apparaitre avec les DEUX : reperee sur SCREEN mondes, confirmee sur CONFIRM mondes neufs.
Donnes a Trou non etudiees : leurs mondes doivent respecter les As annonces.

Usage : python -u scripts/card_blunders.py --state tour3.pt --minutes 300 --part 1 --raw fautes_1.jsonl.gz
        python scripts/card_blunders.py --merge fautes_*.jsonl.gz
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

import numpy as np
import torch

from agents import card_corrector, expert_bot, rollouts
from engine.bidding import Bidding
from engine.cards import NUM_CARDS, NUM_PLAYERS, suit_of, trick_winner
from engine.observation import OBS_DIM, build_fast_into
from scripts import ai_insights as game_ai
from scripts import bid_margin as m
from scripts import train_free_bid
from scripts.eval_vs_random import declarer_successes
from scripts.expert_bid_ab import load_game_ai
from scripts.free_bid_table import clustered
from scripts.train import declarer_role_and_seats, dispatch_play_phase2, real_points_by_seat
from scripts.train_free_bid import deals, load, next_pack, warm_net

SEED = 3_100_000_000  # jamais vues
BLOCK = 50
SCREEN, CONFIRM = 100, 500
TRIES, TRIES_CONFIRM = 1200, 4000  # mondes candidats, avant ponderation par les annonces
MIN_WORLDS = 30  # taille efficace en dessous de laquelle une faute n'est ni confirmee ni ecartee
RATE, HUGE_RATE = 0.01, 0.001  # seuils du verdict
FIRST_TRICK = 0.25
SLIP_CARD = 0.3  # part de cartes au hasard d'un adversaire « varie »
MISERE_LIMIT, OTHER_LIMIT = 0.20, 0.05
HUGE = 0.50  # faute « enorme » : ce qu'un joueur voit
SLIP_SUITE = 0.1
STYLES = ("jeu", "expert", "varie")
STATE = {}  # herite par fork


def duck(game, seat, card):
    """Port de whist-4-it net/whist_table.gd::_misere_duck."""
    trick = game.current_trick
    if game.contract_type != "misere" or seat not in game.declarers or not trick or suit_of(card) != suit_of(trick[0][1]):
        return card
    if game.kind == "piccolo" and game.tricks_won[seat] == 0:
        return card
    led = suit_of(card)
    top = max(c for _, c in trick if suit_of(c) == led)
    if card < top:
        return card
    return max((c for c in game.hands[seat] if suit_of(c) == led and c < top), default=card)


def net_cards(games):
    """Carte des reseaux du jeu (masque legal seul) pour le siege qui joue de chaque donne, sans le garde-fou."""
    out, by_role = [None] * len(games), collections.defaultdict(list)
    for i, g in enumerate(games):
        by_role[g.role_of(g.turn)].append(i)
    for role, idx in by_role.items():
        obs, mask = np.zeros((len(idx), OBS_DIM), dtype=np.float32), np.zeros((len(idx), NUM_CARDS), dtype=bool)
        for row, i in enumerate(idx):
            build_fast_into(obs[row], games[i], games[i].turn)
            mask[row] = games[i].legal_action_mask(games[i].turn)
        logits = game_ai.NETS[role](torch.from_numpy(obs))[0].masked_fill(~torch.from_numpy(mask), -1e9)
        for i, c in zip(idx, logits.argmax(1).tolist()):
            out[i] = c
    return out


def game_card(game, contract):
    seat = game.turn
    if game_ai.hybrid_applies(contract, seat):
        return duck(game, seat, net_cards([game])[0])
    return expert_bot.choose_card(game, seat)


def finish_game(games, contract):
    """Suite jouee comme en jeu, garde-fou compris, un passage de reseau par pas."""
    active = [g for g in games if not g.done]
    while active:
        nets = [g for g in active if game_ai.hybrid_applies(contract, g.turn)]
        for g in active:
            if not game_ai.hybrid_applies(contract, g.turn):
                g.step(g.turn, expert_bot.choose_card(g, g.turn))
        for g, c in zip(nets, net_cards(nets) if nets else ()):
            g.step(g.turn, duck(g, g.turn, c))
        active = [g for g in active if not g.done]


def success(contract, game, decl):
    ok = declarer_successes(contract, game, decl)
    return sum(ok) / len(ok)


def worlds(game, seat, log, nets, keep, tries, rng):
    """Mondes compatibles avec les cartes vues, tires en proportion de la chance d'avoir entendu ces annonces."""
    drawn = [rollouts.determinize(game, seat, rng) for _ in range(tries)]
    played = collections.defaultdict(list)
    for s, c in game.play_log:
        played[s].append(c)
    fixed = {seat} | (set(game.declarers) if getattr(game, "reveal_declarer_hands", False) else set())
    own = getattr(game, "discards", {}).get(seat)
    weights = [1.0] * len(drawn)
    spare = []
    for hands in drawn:  # petite misere : l'ecart cache d'un siege fait partie de la main qui a annonce
        seen = {c for h in hands for c in h} | {c for _, c in game.play_log} | {own}
        spare.append(rng.sample([c for c in range(NUM_CARDS) if c not in seen], NUM_CARDS - len(seen - {None})))
    for s in range(NUM_PLAYERS):
        if s in fixed:
            continue
        first = [sorted(h[s] + played[s] + ([x.pop()] if x else [])) for h, x in zip(drawn, spare)]
        weights = [w * p for w, p in zip(weights, m.likelihoods(s, first, log, nets)[0])]
    ess = sum(weights) ** 2 / sum(w * w for w in weights)
    return [drawn[i] for i in m.systematic(weights, keep, rng)], ess


def slips(games, per_world, rng):
    """ExpertBot aux 4 sieges avec des cartes au hasard, meme hasard pour toutes les cartes d'un monde."""
    for i in range(0, len(games), per_world):
        seed = rng.random()
        for g in games[i:i + per_world]:
            luck = random.Random(seed)
            while not g.done:
                legal = [c for c, ok in enumerate(g.legal_action_mask(g.turn)) if ok]
                x, y = luck.random(), luck.random()
                g.step(g.turn, legal[int(y * len(legal))] if x < SLIP_SUITE else expert_bot.choose_card(g, g.turn))


def values(game, contract, decl, cards, hands_list, camp, rng):
    """-> {suite: {carte: [reussite vue du camp, par monde]}}, {carte: points moyens du siege}, memes mondes pour toutes les cartes."""
    sign, out, points = 1 if camp == "decl" else -1, {}, collections.Counter()
    seat, role = game.turn, declarer_role_and_seats(contract)[0]
    for suite in ("jeu", "expert"):
        games = []
        for hands in hands_list:
            for c in cards:
                g = rollouts.clone_with_hands(game, hands)
                g.step(g.turn, c)
                games.append(g)
        if suite == "jeu":
            finish_game(games, contract)
        elif contract["type"] == "misere":
            rollouts.play_out_expert(games)
        else:
            slips(games, len(cards), rng)
        v = [sign * success(contract, g, decl) for g in games]
        out[suite] = {c: v[i::len(cards)] for i, c in enumerate(cards)}
        for i, g in enumerate(games):
            points[cards[i % len(cards)]] += real_points_by_seat(role, g, contract)[seat] / len(hands_list) / 2
    return out, points


def effective(sample):
    """Taille efficace d'un tirage ou un monde peut revenir plusieurs fois."""
    n = collections.Counter(str(h) for h in sample).values()
    return sum(n) ** 2 / sum(x * x for x in n)


def gap(v, best, card, different):
    d = [a - b for a, b in zip(v[best], v[card])]
    mean = sum(d) / len(d)
    return mean, math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / max(1.0, different))


def judge(game, seat, contract, decl, camp, answers, log, nets, rng):
    """-> {ia: faute confirmee ou None}, taille efficace, IA indecises. Faute : (meilleure carte, {suite: (perte, erreur type)}, points perdus)."""
    limit = MISERE_LIMIT if contract["type"] == "misere" else OTHER_LIMIT
    legal = [c for c, ok in enumerate(game.legal_action_mask(seat)) if ok]
    sample, ess = worlds(game, seat, log, nets, SCREEN, TRIES, rng)
    v, _ = values(game, contract, decl, legal, sample, camp, rng)
    best = max(legal, key=lambda c: sum(v["jeu"][c]) + sum(v["expert"][c]))
    found, unsure = {}, []
    for card in set(answers.values()):
        if card == best or min(gap(v[s], best, card, SCREEN)[0] for s in v) < max(limit / 2, OTHER_LIMIT):  # large en misere : le tri ne doit pas perdre de fautes
            continue
        fresh, _ = worlds(game, seat, log, nets, CONFIRM, TRIES_CONFIRM, rng)
        w, points = values(game, contract, decl, [best, card], fresh, camp, rng)
        different = effective(fresh)
        gaps = {s: gap(w[s], best, card, different) for s in w}
        if different < MIN_WORLDS:
            unsure.append(card)
        elif all(d >= limit and d > 3 * se for d, se in gaps.values()):
            found[card] = (best, gaps, points[best] - points[card])
    return {ia: found.get(card) for ia, card in answers.items()}, ess, [ia for ia, card in answers.items() if card in unsure]


def play_through(hands, dealer, b, camp, rng):
    """Joue la donne, le camp etudie comme en jeu. -> (donne finie, {1er pli ou non: [(position, siege)]} des vrais choix de ce camp)"""
    contract = b.locked_contract
    _, decl = declarer_role_and_seats(contract)
    game = dispatch_play_phase2(contract, [list(h) for h in hands], dealer, b.bid_summary, True)
    style = {s: "jeu" if (s in decl) == (camp == "decl") else rng.choice(STYLES) for s in range(NUM_PLAYERS)}
    spots = {True: [], False: []}
    while not game.done:
        seat = game.turn
        legal = [c for c, ok in enumerate(game.legal_action_mask(seat)) if ok]
        if (seat in decl) == (camp == "decl") and len(legal) > 1 and not getattr(game, "pending_discards", None):
            spots[game.trick_count == 0].append((rollouts.clone_with_hands(game, game.hands), seat))
        if style[seat] == "varie" and rng.random() < SLIP_CARD:
            card = rng.choice(legal)
        else:
            card = expert_bot.choose_card(game, seat) if style[seat] == "expert" else game_card(game, contract)
        game.step(seat, card)
    return game, spots


def audit(hands, dealer, b, log, nets, camp, rng):
    contract = b.locked_contract
    _, decl = declarer_role_and_seats(contract)
    game, spots = play_through(hands, dealer, b, camp, rng)
    first = rng.random() < FIRST_TRICK
    pool = spots[first] or spots[not first]
    if not pool:
        return None, game
    spot, seat = rng.choice(pool)
    answers = {"jeu": game_card(spot, contract), "expert": expert_bot.choose_card(spot, seat)}
    if game_ai.hybrid_applies(contract, seat):
        answers["reseau"] = net_cards([spot])[0]
    if "correcteur" in STATE:
        answers["corrige"] = card_corrector.correct(STATE["correcteur"].get(role_name(contract) + ":" + camp), spot, seat, answers["jeu"])
    t = time.time()
    faults, ess, unsure = judge(spot, seat, contract, decl, camp, answers, log, nets, rng)
    return {"pli": spot.trick_count + 1, "position": len(spot.current_trick) + 1, "main": spot.hands[seat], "siege": seat, "plis": spot.tricks_won,
            "jouees": spot.play_log, "contrat": {k: contract.get(k) for k in ("type", "kind", "level", "declarer", "partner", "declarers", "suit")},
            "reponses": answers, "fautes": faults, "indecis": unsure, "ess": ess, "secondes": time.time() - t}, game


def role_name(contract):
    return "misere_" + contract["kind"] if contract["type"] == "misere" else contract["type"]


def block(seed):
    """Donnes a la suite ; un role deja plein (STATE["plein"]) n'est plus etudie."""
    rng, rows, met = random.Random(seed), [], collections.Counter()
    torch.manual_seed(seed)
    source = deals(rng)
    item = next(source)
    for k in range(BLOCK):
        hands, dealer, trou = item
        table, log = ("Coriaces", "bots")[k % 2], []
        nets = {s: STATE["net"] for s in range(NUM_PLAYERS)} if table == "Coriaces" else {}
        if time.time() > STATE["fin"]:
            break
        if trou is not None:
            b = train_free_bid.auction(nets, hands, dealer, trou)
            item = source.send(next_pack(b, m.points(b, hands, dealer)[1], dealer))
            continue
        met[table] += 1
        b, game = m.finish(Bidding(dealer), hands, nets, log), None
        if not b.general_pass:
            for camp in ("decl", "def"):
                role = role_name(b.locked_contract) + ":" + camp
                met[table + " " + role] += 1
                if not role.startswith(STATE["seul"]) or role in STATE["plein"] or rng.random() >= STATE["part"].get(role, 1.0):
                    continue
                r, game = audit(hands, dealer, b, log, nets, camp, rng)
                if r:
                    rows.append({"bloc": seed, "table": table, "role": role, **r})
            if game is None:
                game = m.points(b, hands, dealer)[1]
        item = source.send(next_pack(b, game, dealer))
    return rows + [{"bloc": seed, "vues": met}]


def bounds(k, n, z=1.96):
    """Intervalle de Wilson a 95 %."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), mid + half


def report(rows):
    met = sum((collections.Counter(r["vues"]) for r in rows if "vues" in r), collections.Counter())
    rows = [r for r in rows if "role" in r]
    print("vues hors Trou :", {t: met[t] for t in ("Coriaces", "bots")})
    print("%-22s %-7s %6s | %6s %17s | %7s %17s | %s" % ("role", "IA", "n", "fautes", "taux (95 %)", "enormes", "taux (95 %)", "points perdus par donne"))
    for role in sorted({r["role"] for r in rows}):
        for table in ("Coriaces", "bots", None):
            mine = [r for r in rows if r["role"] == role and table in (None, r["table"])]
            for ia in ("jeu", "expert", "reseau", "corrige"):
                seen = [r for r in mine if ia in r["reponses"]]
                if not seen:
                    continue
                faults = [r["fautes"][ia] for r in seen if r["fautes"][ia] is not None]
                big = [f for f in faults if min(d for d, _ in f[1].values()) >= HUGE]
                cost = ""
                if table and met[table] and all(len(f) > 2 for f in faults):  # une decision notee par donne : cout d'UNE decision
                    cost = "%.4f" % (sum(f[2] for f in faults) / len(seen) * met[table + " " + role] / met[table])
                cells = [100 * x for k in (faults, big) for x in bounds(len(k), len(seen))]
                print("%-22s %-7s %6d | %6d %6.2f - %6.2f %% | %7d %6.2f - %6.2f %% | %s %s" % (
                    role, ia, len(seen), len(faults), *cells[:2], len(big), *cells[2:], cost, table or "ensemble"))
        mine = [r for r in rows if r["role"] == role]
        faults = [r["fautes"]["jeu"] for r in mine if r["fautes"]["jeu"] is not None]
        big = sum(min(d for d, _ in f[1].values()) >= HUGE for f in faults)
        (low, high), (big_low, big_high) = bounds(len(faults), len(mine)), bounds(big, len(mine))
        print("    VERDICT %s : %s ; indecises %d" % (role, "CONDAMNE" if low > RATE or big_low > HUGE_RATE else
              "SAIN" if high < RATE and big_high < HUGE_RATE else "NON TRANCHE", sum("jeu" in r.get("indecis", ()) for r in mine)))
        ess = sorted(r["ess"] for r in mine)
        print("    taille efficace mediane au tri %.0f ; %.1f s par decision" % (ess[len(ess) // 2], sum(r["secondes"] for r in mine) / len(mine)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", help="IA d'enchere des Coriaces ; sans : depart chaud, essai du script")
    p.add_argument("--minutes", type=float, default=300)
    p.add_argument("--part", type=int, default=1)
    p.add_argument("--target", type=int, default=5000, help="decisions par role, pour ce run")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--only", default="", help="roles qui commencent ainsi, ex. misere_ ou emballage,solo")
    p.add_argument("--corrector", help="agents/card_corrector.py : ajoute la ligne « corrige »")
    p.add_argument("--raw")
    p.add_argument("--merge", nargs="+")
    a = p.parse_args()
    rows = []
    if a.merge:
        for path in a.merge:
            with gzip.open(path, "rt", encoding="utf8") as f:
                rows += [json.loads(x) for x in f]
        return report(rows)
    start = time.time()
    load_game_ai(a.weights)
    train_free_bid.CURRENT_BOTS = True
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    STATE.update(net=load(torch.load(a.state, map_location="cpu")["net"] if a.state else warm_net().state_dict()), plein=set(), part={}, seul=tuple(a.only.split(",")),
                 fin=start + 60 * a.minutes)
    if a.corrector:
        STATE["correcteur"] = card_corrector.load(a.corrector)
    m.STATE["shapes"] = collections.defaultdict(lambda: 1.0) if a.workers == 1 else m.shape_ratio(sum((m.shape_block(SEED + 900_000_000 + i) for i in range(4)), collections.Counter()))
    count, seeds = collections.Counter(), iter(range(SEED + a.part * 1_000_000, SEED + (a.part + 1) * 1_000_000))
    while time.time() < STATE["fin"]:
        batch = [next(seeds) for _ in range(4 * a.workers)]
        if a.workers > 1:  # un pool par lot : les roles pleins sont herites par fork
            with mp.get_context("fork").Pool(a.workers) as pool:
                parts = list(pool.imap(block, batch, chunksize=1))
        else:
            parts = map(block, batch)
        for part in parts:
            rows += part
            count.update(r["role"] for r in part if "role" in r)
        STATE["plein"] = {r for r, n in count.items() if n >= a.target}
        if count and set(count) <= STATE["plein"] and time.time() - start > 30 * a.minutes:
            break
        least = min(count.values(), default=0) + 20  # les roles frequents ne doivent pas prendre tout le temps
        STATE["part"] = {r: min(1.0, least / n) for r, n in count.items()}
        print("%.0f s : %s" % (time.time() - start, dict(count)), flush=True)
    if a.raw:
        with gzip.open(a.raw, "wt", encoding="utf8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    if rows:
        report(rows)
    print("CARD_BLUNDERS_DONE")


if __name__ == "__main__":
    main()
