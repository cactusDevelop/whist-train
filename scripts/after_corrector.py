"""Trois mesures une fois le correcteur de cartes v2 en jeu. Mesure seule. Criteres ecrits avant lancement : docs/mesures/apres-correcteur-20270102.md.

--bids    : les Coriaces annoncent-ils trop d'etalees ou pas assez de solos, maintenant que la carte est mieux jouee ? Une IA a un siege,
            la meme avec une preference decalee pour ces annonces, memes donnes et memes tirages ; la carte est jouee sans v2, avec v2, et
            avec v2 sauf un autre siege (la place de l'humain).
--defence : defense de petite, piccolo et grande, cartes du jeu (reseau) contre ExpertBot.
--grande  : comme --bids, IA sans etalee : et si les defenseurs de grande et de petite jouaient ExpertBot ? Criteres : docs/mesures/defense-grande-20270102.md.
--suites  : une carte choisie par le professeur avec des suites jouees par v2 vaut-elle mieux qu'avec les suites actuelles ? Jugee sur des mondes neufs.

Usage : python -u scripts/after_corrector.py --bids --corrector correcteur_v2.pt --state tour_8.pt --minutes 120 --part 1 --raw r.json.gz
        python scripts/after_corrector.py --merge r_*.json.gz
"""

import argparse
import collections
import copy
import gzip
import json
import multiprocessing as mp
import random
import sys
import time

sys.path.insert(0, ".")

import torch

from agents import card_corrector as cc
from agents import expert_bot, rollouts
from engine.bidding import _ABONDANCE_BASE, _MISERE_BASE, _SOLO_BASE, _SOLO_CHELEM_BASE, MISERE_ORDER
from engine.cards import NUM_PLAYERS
from scripts import bid_margin as m
from scripts import card_blunders as cb
from scripts import raise_on_top_ab
from scripts import train_card, train_free_bid
from scripts.expert_bid_ab import load_game_ai
from scripts.free_bid_table import line
from scripts.train import declarer_role_and_seats, dispatch_play_phase2, real_points_by_seat
from scripts.train_free_bid import auction, deals, load, next_pack, same_auction, warm_net

SEED = 3_700_000_000  # jamais vues
BLOCK = 50
ETALEE = [_MISERE_BASE + MISERE_ORDER.index("etalee")]
SOLO = list(range(_SOLO_BASE, _SOLO_CHELEM_BASE))  # solos et abondances, le role « solo » du correcteur
VARIANTS = {"etalee jamais": (ETALEE, -50.0), "etalee -8": (ETALEE, -8.0), "etalee -4": (ETALEE, -4.0), "etalee -2": (ETALEE, -2.0),
            "solo -1": (SOLO, -1.0), "solo +1": (SOLO, 1.0), "solo +2": (SOLO, 2.0)}
REGIMES = ("sans", "v2", "v2 sauf un siege")
GRANDE, PETITE = ([_MISERE_BASE + MISERE_ORDER.index(k)] for k in ("grande", "petite"))
GRANDE_VARIANTS = {"grande jamais": (GRANDE, -50.0), "grande -4": (GRANDE, -4.0), "grande -2": (GRANDE, -2.0), "grande -1": (GRANDE, -1.0),
                   "petite jamais": (PETITE, -50.0), "petite -2": (PETITE, -2.0)}
GRANDE_REGIMES = ("jeu actuel", "ExpertBot", "ExpertBot sauf un siege")
EXPERT_KINDS = ("misere_grande", "misere_petite")
DEFENCES = ("misere_petite", "misere_piccolo", "misere_grande")
JUDGE_KEEP, JUDGE_TRIES = 100, 1000
STATE = {}  # herite par fork


def shifted(net, ids, bias):
    """Le meme reseau d'enchere, preference decalee pour ces annonces."""
    out = copy.deepcopy(net)
    out.policy_head.bias.data[ids] += bias
    return out


def part_of(contract, seat, decl, parts):
    return parts.get(cb.role_name(contract) + (":decl" if seat in decl else ":def"))


def play(b, hands, dealer, parts, skip=None, expert_def=False):
    """La donne jouee comme en jeu, corrigee a tous les sieges sauf skip. expert_def : la defense joue ExpertBot, sauf skip. -> (points des 4 sieges, donne finie)"""
    if b.general_pass:
        return [0.0] * NUM_PLAYERS, None
    contract = b.locked_contract
    kind, decl = declarer_role_and_seats(contract)
    game = dispatch_play_phase2(contract, [list(h) for h in hands], dealer, b.bid_summary, True)
    while not game.done:
        seat = game.turn
        card = cb.game_card(game, contract)
        if not getattr(game, "pending_discards", None):
            if expert_def and seat not in decl and seat != skip:
                card = expert_bot.choose_card(game, seat)
            elif seat != skip:
                card = cc.correct(part_of(contract, seat, decl, parts), game, seat, card)
        game.step(seat, card)
    return real_points_by_seat(kind, game, contract), game


def use_current_cards(path, expert_kinds=()):
    """Notes et matchs d'encheres joues avec le correcteur ; expert_kinds : contrats defendus par ExpertBot. A appeler avant le fork."""
    parts = cc.load(path)

    def cards(b, hands, dealer, human):
        return play(b, hands, dealer, parts, human, expert_def=cb.role_name(b.locked_contract) in expert_kinds)
    raise_on_top_ab.CARDS = cards


def label(b, seat):
    """Contrat de la donne, vu de ce siege."""
    if b.general_pass:
        return "redonne"
    decl = declarer_role_and_seats(b.locked_contract)[1]
    return cb.role_name(b.locked_contract) + (":decl" if seat in decl else ":def")


def bids_block(seed):
    rng, out = random.Random(seed), []
    source = deals(rng)
    item = next(source)
    for k in range(BLOCK):
        if time.time() > STATE["fin"]:
            break
        hands, dealer, trou = item
        table, seat, draw = ("IA", "bots")[k % 2], rng.randrange(NUM_PLAYERS), rng.randrange(2 ** 31)
        human = rng.choice([s for s in range(NUM_PLAYERS) if s != seat])
        nets = {s: STATE["net"] for s in range(NUM_PLAYERS) if s == seat or table == "IA"}

        def bid(net):
            torch.manual_seed(draw)
            return auction({**nets, seat: net}, hands, dealer, trou)

        def scores(b):
            """Points et reussite du siege, un par regime ; rien a corriger : un seul jeu suffit."""
            grande = STATE.get("grande")
            one, game = play(b, hands, dealer, STATE["parts"], human) if grande and trou is None else play(b, hands, dealer, {})
            ok = None if game is None else cb.success(b.locked_contract, game, declarer_role_and_seats(b.locked_contract)[1])
            pts, won, every = [one[seat]], [ok], [one]
            live = game is not None and trou is None and any(x.startswith(cb.role_name(b.locked_contract) + ":") for x in STATE["parts"])
            if grande:
                live = game is not None and trou is None and cb.role_name(b.locked_contract) in EXPERT_KINDS
            for skip in (None, human):
                p, g = play(b, hands, dealer, STATE["parts"], skip, expert_def=bool(grande)) if live else (one, game)
                pts.append(p[seat])
                every.append(p)
                won.append(None if g is None else cb.success(b.locked_contract, g, declarer_role_and_seats(b.locked_contract)[1]))
            return pts, won, game, every

        b = bid(STATE["net"])
        pts, won, game, every = scores(b)
        gains, after = {}, {}
        if trou is None:  # donnes a Trou jamais corrigees : hors mesure
            seen = [(b, pts)]
            for name, net in STATE["variants"].items():
                other = bid(net)
                after[name] = label(other, seat)
                twin = next((p for x, p in seen if same_auction(x, other)), None)
                if twin is None:
                    twin = scores(other)[0]
                    seen.append((other, twin))
                if twin is not pts:
                    gains[name] = [x - y for x, y in zip(twin, pts)]
            out.append({"bloc": seed, "table": table, "contrat": label(b, seat), "points": pts, "reussite": won, "gains": gains, "apres": after})
            if game is not None and table == "bots" and cb.role_name(b.locked_contract) in EXPERT_KINDS:
                decl = [s for s in declarer_role_and_seats(b.locked_contract)[1] if s != seat]  # annonce par les bots normaux
                if decl:
                    out[-1]["bots"] = [sum(x[s] for s in decl) / len(decl) for x in every]
        item = source.send(next_pack(b, game, dealer))
    return out


def defence_block(seed):
    out = []
    for table, hands, dealer, b, _, _ in train_card.contracts(seed, BLOCK):
        kind = cb.role_name(b.locked_contract)
        row = {"bloc": seed, "table": table, "contrat": kind}
        if kind in DEFENCES:
            decl = declarer_role_and_seats(b.locked_contract)[1]
            new, old = play(b, hands, dealer, {}, expert_def=True)[0], play(b, hands, dealer, {})[0]
            away = [s for s in range(NUM_PLAYERS) if s not in decl]
            if away:  # quatre declarants : personne en defense
                row["gain"] = sum(new[s] - old[s] for s in away) / len(away)
        out.append(row)
    return out


def finish_corrected(games, contract, parts):
    """card_blunders.finish_game, chaque carte corrigee comme en jeu ; un lot par role et par pas."""
    decl = declarer_role_and_seats(contract)[1]
    active = [g for g in games if not g.done]
    while active:
        by_net = [g for g in active if cb.game_ai.hybrid_applies(contract, g.turn)]
        cards = {id(g): cb.duck(g, g.turn, c) for g, c in zip(by_net, cb.net_cards(by_net) if by_net else ())}
        for g in active:
            if id(g) not in cards:
                cards[id(g)] = expert_bot.choose_card(g, g.turn)
        for camp in (True, False):
            mine = [g for g in active if (g.turn in decl) == camp]
            part = part_of(contract, mine[0].turn, decl, parts) if mine else None
            if part is None:
                continue
            x = torch.stack([torch.from_numpy(cc.inputs(g, g.turn, cards[id(g)])) for g in mine])
            mask = torch.tensor([g.legal_action_mask(g.turn) for g in mine], dtype=torch.bool)
            best = cc.gains(part["net"], x, mask, torch.tensor([cards[id(g)] for g in mine])).max(1)
            for g, gain, c in zip(mine, best.values.tolist(), best.indices.tolist()):
                if gain > part["seuil"]:
                    cards[id(g)] = c
        for g in active:
            g.step(g.turn, cards[id(g)])
        active = [g for g in active if not g.done]


def suite(spot, contract, cards, worlds, how, rng):
    """-> ({carte: points moyens du siege}, secondes)"""
    seat, kind, start = spot.turn, declarer_role_and_seats(contract)[0], time.time()
    games = []
    for hands in worlds:
        for c in cards:
            g = rollouts.clone_with_hands(spot, hands)
            g.step(seat, c)
            games.append(g)
    if how == "v2":
        finish_corrected(games, contract, STATE["parts"])
    elif how == "jeu":
        cb.finish_game(games, contract)
    elif contract["type"] == "misere":
        rollouts.play_out_expert(games)
    else:
        cb.slips(games, len(cards), rng)
    total = collections.Counter()
    for i, g in enumerate(games):
        total[cards[i % len(cards)]] += real_points_by_seat(kind, g, contract)[seat] / len(worlds)
    return total, time.time() - start


def suites_block(seed):
    rng, out = random.Random(seed + 3), []
    for table, hands, dealer, b, log, nets in train_card.contracts(seed, BLOCK):
        contract = b.locked_contract
        decl = declarer_role_and_seats(contract)[1]
        for role, part in STATE["parts"].items():
            kind, camp = role.split(":")
            if cb.role_name(contract) != kind:
                continue
            for spot, seat in train_card.pick(cb.play_through(hands, dealer, b, camp, rng)[1], 1, rng):
                legal = [c for c, ok in enumerate(spot.legal_action_mask(seat)) if ok]
                base = cb.game_card(spot, contract)
                start = time.time()
                first = cb.worlds(spot, seat, log, nets, train_card.KEEP, train_card.TRIES, rng)[0]
                draw = time.time() - start
                jeu, v2, expert = (suite(spot, contract, legal, first, how, rng) for how in ("jeu", "v2", "expert"))
                pick = {"actuel": max(legal, key=lambda c: jeu[0][c] + expert[0][c]), "v2": max(legal, key=lambda c: v2[0][c] + expert[0][c]),
                        "v2 seul": max(legal, key=lambda c: v2[0][c]), "correcteur v2": cc.correct(part, spot, seat, base)}
                fresh = cb.worlds(spot, seat, log, nets, JUDGE_KEEP, JUDGE_TRIES, rng)[0]
                true = suite(spot, contract, sorted({base, *pick.values()}), fresh, "v2", rng)[0]
                out.append({"bloc": seed, "table": table, "role": role, "cartes": pick, "gain": {k: true[c] - true[base] for k, c in pick.items()},
                            "secondes": {"actuel": draw + jeu[1] + expert[1], "v2": draw + v2[1] + expert[1], "v2 seul": draw + v2[1]}})
    return out


def report(mode, rows):
    print("=== %s : %d lignes ===" % (mode, len(rows)))
    if mode in ("bids", "grande"):
        variants, regimes, watched = (VARIANTS, REGIMES, "misere_etalee") if mode == "bids" else (GRANDE_VARIANTS, GRANDE_REGIMES, None)
        for table in ("IA", "bots"):
            mine = [r for r in rows if r["table"] == table]
            print("--- table %s, %d donnes ; points de l'IA par donne : %s" % (table, len(mine), ", ".join(regimes)))
            for name, n in sorted(collections.Counter(r["contrat"] for r in mine).items()):
                x = [r for r in mine if r["contrat"] == name]
                won = ["%.1f" % (100 * sum(r["reussite"][i] for r in x) / n) for i in range(3)] if name != "redonne" else []
                print("  %-22s %6.2f %% des donnes ; points %s ; contrat reussi %s %%" % (
                    name, 100 * n / len(mine), " ".join("%+.2f" % (sum(r["points"][i] for r in x) / n) for i in range(3)), " ".join(won)))
        if mode == "grande":
            for kind in EXPERT_KINDS:
                for i, regime in enumerate(regimes):
                    line("%s annoncee par l'IA, %s : points" % (kind, regime), [(r["bloc"], r["points"][i]) for r in rows if r["contrat"] == kind + ":decl"])
                    line("%s annoncee par les bots, %s : points" % (kind, regime), [(r["bloc"], r["bots"][i]) for r in rows if "bots" in r and r["contrat"].startswith(kind + ":")])
        for name in variants:
            changed = sum(name in r["gains"] for r in rows)
            print("%s : %.2f %% de donnes changees" % (name, 100 * changed / max(1, len(rows))))
            told = [r for r in rows if "apres" in r]
            if told:
                kind = watched or "misere_" + name.split()[0]
                n = [sum(x == kind + ":decl" for x in y) for y in ([r["contrat"] for r in told], [r["apres"][name] for r in told])]
                print("  %s jouees par l'IA : %d -> %d (%.0f %% restent)" % (kind, *n, 100 * n[1] / max(1, n[0])))
            for i, regime in enumerate(regimes):
                for table in ("IA", "bots", None) if i == 2 else (None,):
                    line("%s, %s" % (regime, table or "deux tables"), [(r["bloc"], r["gains"].get(name, (0.0,) * 3)[i]) for r in rows if table in (None, r["table"])])
    elif mode == "defence":
        for table in ("Coriaces", "bots"):
            mine = [r for r in rows if r["table"] == table]
            print("%s :" % table, {k: "%.2f %%" % (100 * n / len(mine)) for k, n in collections.Counter(r["contrat"] for r in mine).most_common()})
        for kind in DEFENCES:
            for table in ("Coriaces", "bots", None):
                line("%s, %s : ExpertBot - reseau" % (kind, table or "deux tables"), [(r["bloc"], r["gain"]) for r in rows if r["contrat"] == kind and "gain" in r and table in (None, r["table"])])
    else:
        for role in sorted({r["role"] for r in rows}):
            x = [r for r in rows if r["role"] == role]
            print("--- %s : %d positions ; gain sur la carte du jeu, mondes neufs joues par v2" % (role, len(x)))
            for k in ("actuel", "v2", "v2 seul", "correcteur v2"):
                line("%s (%.2f s)" % (k, sum(r["secondes"].get(k, 0.0) for r in x) / len(x)), [(r["bloc"], r["gain"][k]) for r in x])
            for k in ("v2", "v2 seul"):
                line("%s - actuel (autre carte %.1f %%)" % (k, 100 * sum(r["cartes"][k] != r["cartes"]["actuel"] for r in x) / len(x)),
                     [(r["bloc"], r["gain"][k] - r["gain"]["actuel"]) for r in x])
            line("actuel - correcteur v2", [(r["bloc"], r["gain"]["actuel"] - r["gain"]["correcteur v2"]) for r in x])


def setup(weights, corrector, state, fin, grande=False):
    load_game_ai(weights)
    train_free_bid.CURRENT_BOTS = True
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    net = load(torch.load(state, map_location="cpu")["net"] if state else warm_net().state_dict())
    if grande:
        net = shifted(net, *VARIANTS["etalee jamais"])
    STATE.update(net=net, parts=corrector, fin=fin, grande=grande, variants={k: shifted(net, *v) for k, v in (GRANDE_VARIANTS if grande else VARIANTS).items()})
    train_card.STATE.update(net=net, fin=fin)


def main():
    p = argparse.ArgumentParser()
    for mode in ("bids", "grande", "defence", "suites"):
        p.add_argument("--" + mode, dest="mode", action="store_const", const=mode)
    p.add_argument("--corrector")
    p.add_argument("--state")
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--part", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--raw")
    p.add_argument("--merge", nargs="+")
    a = p.parse_args()
    if a.merge:
        rows, seen, used = collections.defaultdict(list), set(), set()
        for path in a.merge:
            with gzip.open(path, "rt", encoding="utf8") as f:
                x = json.load(f)
            assert (x["mode"], x["part"]) not in seen, "partie en double"
            seen.add((x["mode"], x["part"]))
            used.add(x.get("correcteur", "correcteur_v2.pt"))
            assert len(used) == 1, "correcteurs melanges"
            rows[x["mode"]] += x["rows"]
        for mode, x in rows.items():
            report(mode, x)
        return
    setup(a.weights, cc.load(a.corrector), a.state, time.time() + 60 * a.minutes, a.mode == "grande")
    if a.mode == "suites":
        m.STATE["shapes"] = m.shape_ratio(sum((m.shape_block(cb.SEED + 900_000_000 + i) for i in range(4)), collections.Counter()))
    block = {"bids": bids_block, "grande": bids_block, "defence": defence_block, "suites": suites_block}[a.mode]
    rows, seeds = [], iter(range(SEED + a.part * 1_000_000, SEED + (a.part + 1) * 1_000_000))
    with mp.get_context("fork").Pool(a.workers) as pool:
        while time.time() < STATE["fin"]:
            for x in pool.imap_unordered(block, [next(seeds) for _ in range(4 * a.workers)]):
                rows += x
    with gzip.open(a.raw, "wt", encoding="utf8") as f:
        json.dump({"mode": a.mode, "part": a.part, "correcteur": a.corrector, "rows": rows}, f)
    report(a.mode, rows)
    print("AFTER_CORRECTOR_DONE")


if __name__ == "__main__":
    main()
