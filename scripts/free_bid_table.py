"""Mesures (cloud) sur l'IA d'enchere libre, sans entrainement. Criteres ecrits avant lancement : docs/mesures/table-ia-libre-20261228.md.

variantes : l'IA telle quelle (annonces tirees) contre 3 variantes au meme siege, memes donnes, memes tirages : moyenne de ses 5 dernieres
versions, annonces tirees a temperature 0.5, annonce la plus probable. Contre 3 bots, puis contre 3 IA telles quelles.
humain : un humain simule (PROFILES, ni routage ni reseaux) avec 3 IA, contre le meme avec 3 bots du jeu. Meme jeu de la carte.

Donnes fixees d'avance (blocs de BLOCK donnes a la suite, une graine par bloc) : memes donnes quelle que soit la machine.
Usage : python -u scripts/free_bid_table.py --state free_bid.pt --mode variantes --deals 200000 --seed 1
"""

import argparse
import collections
import csv
import gzip
import math
import multiprocessing as mp
import random
import sys
import time

sys.path.insert(0, ".")

import torch

from agents import expert_bot
from engine.bidding import ACTION_RAISE, bid_action_to_dict
from engine.cards import NUM_PLAYERS
from scripts import ai_insights as game_ai
from scripts.bluff_ab import top_contract
from scripts.eval_vs_random import declarer_successes
from scripts.expert_bid_ab import load_game_ai
from scripts.raise_on_top_ab import clustered, points
from scripts.train import declarer_role_and_seats, dispatch_play_phase2, real_points_by_seat
from scripts.train_free_bid import POOL_EVERY, POOL_MAX, auction, deals, load, next_pack, same_auction, warm_net

BLOCK = 100
SEED = 281_228_000
LAST = 5
VARIANTS = ("moyenne", "T0.5", "T0")
HUMANS = ("joueur_1027", "joueur_0927", "bruite25")
STATE = {}  # herite par fork


class Player:
    """Le reseau avec des annonces plus ou moins tirees au sort. Le tirage a toujours lieu : la suite du hasard reste commune."""

    def __init__(self, net, temperature):
        self.net, self.temperature = net, temperature

    def act(self, obs, mask):
        logits = self.net(obs.unsqueeze(0))[0].squeeze(0).masked_fill(~mask, -1e9)
        action = torch.distributions.Categorical(logits=logits / (self.temperature or 1.0)).sample()
        return int(action if self.temperature else logits.argmax()), None, None


def ages(seed, rounds):
    """Tour de chaque version enregistree par train_free_bid.main (retraits tires d'une graine connue)."""
    past = []
    for r in range(0, rounds, POOL_EVERY):
        if len(past) == POOL_MAX:
            past.pop(random.Random(seed * 10_000_000 + r).randrange(1, POOL_MAX - 1))
        past.append(r)
    return past


def average(states):
    return {k: sum(s[k] for s in states) / len(states) for k in states[0]}


def players(ck):
    base = load(ck["net"])
    out = {"telle quelle": Player(base, 1.0), "T0.5": Player(base, 0.5), "T0": Player(base, 0)}
    out["moyenne"] = Player(load(average(ck["past"][-LAST:])), 1.0)
    return out


def block_deals(seed):
    """-> (generateur, hasard) ; l'appelant rend le paquet par send()."""
    rng = random.Random(seed)
    return deals(rng), rng


def variants_block(seed):
    source, rng = block_deals(seed)
    item = next(source)
    rows, seen = [], collections.defaultdict(collections.Counter)
    for _ in range(BLOCK):
        hands, dealer, trou = item
        seat, draw = rng.randrange(NUM_PLAYERS), rng.randrange(2 ** 31)
        base = STATE["telle quelle"]
        ref_b = auction({}, hands, dealer, trou)
        ref, game = points(ref_b, hands, dealer)
        for table in ("bots", "IA"):
            others = {} if table == "bots" else {s: base for s in range(NUM_PLAYERS) if s != seat}
            played = {}
            for name in ("telle quelle",) + VARIANTS:
                torch.manual_seed(draw)
                b = auction({**others, seat: STATE[name]}, hands, dealer, trou, steps={seat: []}, seen=seen[(table, name)])
                twin = next((v for v in played.values() if same_auction(v[0], b)), None)
                played[name] = (b, twin[1] if twin else points(b, hands, dealer)[0][seat])
            if table == "bots":
                rows.append(("telle quelle - bot", seed, played["telle quelle"][1] - ref[seat]))
            rows += [("%s, table %s" % (v, table), seed, played[v][1] - played["telle quelle"][1]) for v in VARIANTS]
        for name in ("telle quelle",) + VARIANTS:  # bluffeur force contre 3 fois cette variante
            others, bluffs = {s: STATE[name] for s in range(NUM_PLAYERS) if s != seat}, {}
            torch.manual_seed(draw)
            b = auction(others, hands, dealer, trou, bluffs=bluffs)
            if seat in bluffs:
                torch.manual_seed(draw)
                forced = auction(others, hands, dealer, trou, forced=(seat, bluffs[seat][0]))
                rows.append(("bluffeur force contre 3 %s" % name, seed, points(forced, hands, dealer)[0][seat] - points(b, hands, dealer)[0][seat]))
        item = source.send(next_pack(ref_b, game, dealer))
    return rows, dict(seen)


def play(b, hands, dealer, human):
    """Comme game_ai.play, mais le siege humain joue son profil, sans les reseaux du jeu. -> (points, jeu, declarants)."""
    if b.general_pass:
        return [0.0] * NUM_PLAYERS, None, set()
    contract = b.locked_contract
    role, decl = declarer_role_and_seats(contract)
    game = dispatch_play_phase2(contract, [list(h) for h in hands], dealer, b.bid_summary, True)
    while not game.done:
        seat = game.turn
        if seat != human[0] and game_ai.hybrid_applies(contract, seat):
            mask = torch.tensor(game.legal_action_mask(seat), dtype=torch.bool)
            obs = torch.tensor(game.observation(seat), dtype=torch.float32)
            card = game_ai.NETS[game.role_of(seat)].act_greedy(obs, mask)
        else:
            expert_bot.set_bid_params(human[1] if seat == human[0] else {})
            card = expert_bot.choose_card(game, seat)
        game.step(seat, card)
    expert_bot.set_bid_params({})
    return real_points_by_seat(role, game, contract), game, set(decl)


def place(b, seat, decl):
    """Issue de la donne pour ce siege : son contrat, ou celui des autres selon ce qu'est devenue sa proposition."""
    if b.general_pass:
        return "redonne"
    c = b.locked_contract
    if seat in decl:
        return "avec lui, %s" % (game_ai.contract_key(c) if c["type"] == "emballage" else c["type"])
    packed = [x for x in b.contracts if x["type"] == "emballage" and seat in (x["declarer"], x["partner"])]
    if packed:
        mate = packed[-1]["partner"] if seat == packed[-1]["declarer"] else packed[-1]["declarer"]
        return "contre lui, son ex-partenaire declarant" if mate in decl else "contre lui, son emballage depasse"
    return "contre lui, propose sans etre emballe" if any(b.bid_summary[seat]["proposed"]) else "contre lui, n'a pas propose"


def role_of(b, seat, decl):
    """Son role dans l'emballage joue : sa proposition emballee par un autre, ou lui emballeur ; sinon vide."""
    c = None if b.general_pass else b.locked_contract
    if c is None or c["type"] != "emballage" or seat not in decl:
        return ""
    return "proposeur" if seat == c["declarer"] else "emballeur"


class SoloSix:
    """L'IA emballeur a 8 face a un Solo 6 : note la premiere fois ; force=True : y remonte au lieu de se coucher."""

    def __init__(self, force=False):
        self.force, self.case = force, None

    def __call__(self, b, seat, mask, action):
        ci, top = b.lie_contract_index[seat], top_contract(b)
        if self.case is None and ci != -1 and top is not None and b._ladder_key(top) == "solo-6":
            c = b.contracts[ci]
            if c["type"] == "emballage" and c["level"] == 8 and seat == c["spokesperson"] and mask[ACTION_RAISE]:
                self.case = (seat, bid_action_to_dict(action)["action"], top["declarer"], top["suit"])
                if self.force:
                    return ACTION_RAISE
        return action


def human_block(seed):
    source, rng = block_deals(seed)
    item = next(source)
    out = []
    for _ in range(BLOCK):
        hands, dealer, trou = item
        seat, draw = rng.randrange(NUM_PLAYERS), rng.randrange(2 ** 31)
        for profile in HUMANS:
            human = (seat, expert_bot.PROFILES[profile])
            ai, arms, watch = {s: STATE["telle quelle"] for s in range(NUM_PLAYERS) if s != seat}, {}, SoloSix()
            for arm in ("bots", "IA"):
                torch.manual_seed(draw)
                b = auction(ai if arm == "IA" else {}, hands, dealer, trou, human=human, override=watch if arm == "IA" else None)
                pts, game, decl = play(b, hands, dealer, human)
                c = None if b.general_pass else b.locked_contract
                arms[arm] = {"pts": pts, "contrat": "redonne" if c is None else game_ai.contract_key(c), "decl": decl,
                             "ok": [] if c is None else declarer_successes(c, game, decl), "propose": any(b.bid_summary[seat]["proposed"]), "place": place(b, seat, decl),
                             "role": role_of(b, seat, decl),
                             "b": b, "game": game}
            solo = None
            if watch.case is not None:
                me, did, who, suit = watch.case
                solo = {"fait": did, "honnete": expert_bot.estimate_tricks(hands[who], suit) >= 6, "gain": None}
                if did in ("pass", "pass_parole"):
                    torch.manual_seed(draw)
                    b = auction(ai, hands, dealer, trou, human=human, override=SoloSix(force=True))
                    solo["gain"] = play(b, hands, dealer, human)[0][me] - arms["IA"]["pts"][me]
            if profile == HUMANS[0]:
                follow = next_pack(arms["bots"]["b"], arms["bots"]["game"], dealer)
            for a in arms.values():
                del a["b"], a["game"]
            out.append((profile, seed, seat, arms, solo))
        item = source.send(follow)
    return out


def line(label, rows):
    """rows : [(bloc, valeur)]"""
    if len(rows) < 2:
        print("  %-62s n %d" % (label, len(rows)))
        return
    n, m, se = clustered([(None, b, v) for b, v in rows])
    print("  %-62s %+8.3f +-%.3f  z %+6.1f  borne basse 95 %% %+.3f  (n %d)" % (label, m, se, m / se if se else 0.0, m - 1.645 * se, n))


def rate(rows):
    return "%5.1f %% (n %d)" % (100.0 * sum(rows) / len(rows), len(rows)) if rows else "n 0"


def report_variants(parts):
    by, seen = collections.defaultdict(list), collections.defaultdict(collections.Counter)
    for rows, s in parts:
        for name, block, v in rows:
            by[name].append((block, v))
        for k, c in s.items():
            seen[k] += c
    print("points par donne (bluffeur : par bluff), variante moins IA telle quelle sauf mention")
    for name in sorted(by):
        line(name, by[name])
    for (table, name), c in sorted(seen.items()):
        solo = sum(v for k, v in c.items() if k[0] == "solo6")
        stay = solo - sum(v for k, v in c.items() if k[0] in ("remonte", "parole"))
        print("  table %-4s %-13s bluff Solo 6 %.1f %% de %d occasions ; face a un Solo 6 : couche %.1f %%, passe parole %.1f %% de %d" % (
            table, name, 100.0 * c["bluff fait"] / max(1, c["bluff possible"]), c["bluff possible"], 100.0 * stay / max(1, solo),
            100.0 * sum(v for k, v in c.items() if k[0] == "parole") / max(1, solo), solo))


def report_places(label, rows):
    """D'ou vient l'ecart de points de l'humain sur ces donnes, par issue dans chaque bras."""
    n = len(rows)
    print("  decomposition, %s (%d donnes)" % (label, n))
    for arm in ("bots", "IA"):
        by = collections.defaultdict(list)
        for r in rows:
            by[r[3][arm]["place"]].append(r[3][arm]["pts"][r[2]])
        for k, v in sorted(by.items()):
            print("    avec 3 %-4s : %-40s %5.1f %% des cas, %+.3f par cas" % (arm, k, 100.0 * len(v) / n, sum(v) / len(v)))
    pairs = collections.defaultdict(list)
    for r in rows:
        pairs[(r[3]["bots"]["place"], r[3]["IA"]["place"])].append((r[1], r[3]["IA"]["pts"][r[2]] - r[3]["bots"]["pts"][r[2]]))
    total = sum(d for v in pairs.values() for _, d in v) / n
    print("    ecart total %+.3f ; 20 plus grandes parts (bots -> IA), les autres omises" % total)
    for (a, c), v in sorted(pairs.items(), key=lambda kv: -abs(sum(d for _, d in kv[1])))[:20]:
        line("part %+.3f : %s -> %s" % (sum(d for _, d in v) / n, a, c), v)


def same_mix(cells, floor=100):
    """Ecart de reussite IA - bots a repartition egale, sur les cases d'au moins `floor` essais dans les deux bras.
    -> (ecart au melange des bots, au melange des IA, part couverte des bots, des IA) ou None."""
    keys = [k for k in cells["bots"] if min(len(cells["bots"][k]), len(cells["IA"].get(k, ()))) >= floor]
    if not keys:
        return None
    gap = {k: sum(cells["IA"][k]) / len(cells["IA"][k]) - sum(cells["bots"][k]) / len(cells["bots"][k]) for k in keys}
    out, cover = [], []
    for arm in ("bots", "IA"):
        n = sum(len(cells[arm][k]) for k in keys)
        out.append(sum(gap[k] * len(cells[arm][k]) for k in keys) / n)
        cover.append(n / sum(map(len, cells[arm].values())))
    return out + cover


def report_packs(rows):
    """Critere 2.2 : emballages avec lui, toutes les donnes, par role et niveau."""
    cells = {arm: collections.defaultdict(list) for arm in ("bots", "IA")}
    for r in rows:
        for arm in cells:
            x = r[3][arm]
            if x["role"]:
                cells[arm][(x["role"], x["contrat"])] += x["ok"]
    print("  emballages avec lui, toutes les donnes : avec 3 bots | avec 3 IA")
    for k in sorted(set(cells["bots"]) | set(cells["IA"])):
        print("    %-9s %-13s %-20s | %s" % (k + (rate(cells["bots"].get(k)), rate(cells["IA"].get(k)))))
    levels = {arm: collections.defaultdict(list) for arm in cells}
    for arm in cells:
        for (_, level), v in cells[arm].items():
            levels[arm][level] += v
    for label, c in (("niveaux egaux", levels), ("roles et niveaux egaux", cells)):
        m = same_mix(c)
        if m:
            print("    ecart de reussite a %s : %+.1f points de %% (melange des bots, %.0f %% couverts), %+.1f (melange des IA, %.0f %%)" % (
                label, 100 * m[0], 100 * m[2], 100 * m[1], 100 * m[3]))


def report_against(rows):
    """Contrats joues contre lui, toutes les donnes : frequence, reussite, ses points."""
    print("  contrats contre lui, toutes les donnes")
    for arm in ("bots", "IA"):
        by = collections.defaultdict(list)
        for r in rows:
            x = r[3][arm]
            if x["decl"] and r[2] not in x["decl"]:
                by[x["contrat"].split("-")[0]].append(r)
        for k, v in sorted(by.items()):
            print("    avec 3 %-4s : %-9s %5.1f %% des donnes, reussis %s, points de l'humain %+.3f par cas" % (
                arm, k, 100.0 * len(v) / len(rows), rate([o for r in v for o in r[3][arm]["ok"]]), sum(r[3][arm]["pts"][r[2]] for r in v) / len(v)))


def save_raw(path, parts):
    """Une ligne par donne, profil et bras."""
    with gzip.open(path, "wt", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["bloc", "donne", "profil", "siege", "bras", "pts0", "pts1", "pts2", "pts3", "contrat", "declarants", "reussi", "propose", "role", "issue"])
        for part in parts:
            for i, (profile, block, seat, arms, _) in enumerate(part):
                for arm, x in arms.items():
                    w.writerow([block, i // len(HUMANS), profile, seat, arm, *x["pts"], x["contrat"], "".join(map(str, sorted(x["decl"]))),
                                "".join(str(int(o)) for o in x["ok"]), int(x["propose"]), x["role"], x["place"]])


def report_human(parts):
    rows = [r for p in parts for r in p]
    for profile in HUMANS:
        mine = [r for r in rows if r[0] == profile]
        print("=== humain simule : %s (%d donnes) ===" % (profile, len(mine)))
        diff = [(r[1], r[3]["IA"]["pts"][r[2]] - r[3]["bots"]["pts"][r[2]]) for r in mine]
        line("points de l'humain, avec 3 IA moins avec 3 bots", diff)
        line("  donnes ou il propose dans le bras bots (critere 1)", [d for d, r in zip(diff, mine) if r[3]["bots"]["propose"]])
        for label, keep in (("dans le bras IA", lambda b, i: i), ("dans les deux", lambda b, i: b and i), ("dans aucun", lambda b, i: not b and not i)):
            line("  donnes ou il propose %s" % label, [d for d, r in zip(diff, mine) if keep(r[3]["bots"]["propose"], r[3]["IA"]["propose"])])
        report_places("il propose dans le bras bots", [r for r in mine if r[3]["bots"]["propose"]])
        report_places("toutes", mine)
        report_packs(mine)
        report_against(mine)
        for arm in ("bots", "IA"):
            a = [(r[2], r[3][arm]) for r in mine]
            emb = [ok for s, x in a if s in x["decl"] and x["contrat"].startswith("emballage") for ok in x["ok"]]
            print("  avec 3 %-4s : points de l'humain %+.3f ; emballages avec lui reussis %s ; redonnes %.2f %% ; il est declarant %.1f %%" % (
                arm, sum(x["pts"][s] for s, x in a) / len(a), rate(emb), 100.0 * sum(x["contrat"] == "redonne" for _, x in a) / len(a),
                100.0 * sum(s in x["decl"] for s, x in a) / len(a)))
        print("  contrats avec un siege IA (bot) declarant : IA reussite | bot reussite | points des 3 sieges, IA moins bots, memes donnes")
        cells = {arm: collections.defaultdict(list) for arm in ("bots", "IA")}
        for r in mine:
            for arm in cells:
                x = r[3][arm]
                if x["decl"] - {r[2]}:
                    cells[arm][x["contrat"]].append(r)
        for k in sorted(set(cells["IA"]) | set(cells["bots"])):
            ok = {arm: [o for r in cells[arm][k] for o in r[3][arm]["ok"]] for arm in cells}
            line("%s : IA %s | bot %s" % (k, rate(ok["IA"]), rate(ok["bots"])), [
                (r[1], sum(r[3]["IA"]["pts"][s] - r[3]["bots"]["pts"][s] for s in range(NUM_PLAYERS) if s != r[2])) for r in cells["IA"][k]])
        cases = [(r[1], r[4]) for r in mine if r[4] is not None]
        for honest in (True, False):
            some = [(b, x) for b, x in cases if x["honnete"] == honest]
            print("  IA emballeur a 8 face a un Solo 6 %s : %.3f %% des donnes, %s" % (
                "honnete" if honest else "sans la main", 100.0 * len(some) / len(mine), dict(collections.Counter(x["fait"] for _, x in some))))
            for did in ("pass", "pass_parole"):
                line("    remonter au lieu de %s, points de l'emballeur" % did, [(b, x["gain"]) for b, x in some if x["fait"] == did])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", help="sans : depart chaud, essai du script")
    p.add_argument("--mode", choices=("variantes", "humain"), required=True)
    p.add_argument("--deals", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--raw", help="mode humain : fichier .csv.gz, une ligne par donne, profil et bras")
    a = p.parse_args()
    load_game_ai(a.weights)
    torch.set_grad_enabled(False)
    if a.state:
        ck = torch.load(a.state, map_location="cpu")
        print("IA entrainee sur %d donnes, %d tours ; versions moyennees : tours %s" % (
            ck["deals"], ck["rounds"], ages(ck["args"]["seed"], ck["rounds"])[-LAST:]))
        assert len(ck["past"]) == len(ages(ck["args"]["seed"], ck["rounds"]))
    else:
        ck = {"net": warm_net().state_dict()}
        ck["past"] = [ck["net"]] * LAST
    STATE.update(players(ck))
    work = variants_block if a.mode == "variantes" else human_block
    seeds = [SEED + (a.mode == "humain") * 500_000_000 + a.seed * 10_000_000 + i for i in range(a.deals // BLOCK)]
    start, parts = time.time(), []
    pool = mp.get_context("fork").Pool(a.workers) if a.workers > 1 else None
    for part in pool.imap_unordered(work, seeds) if pool else map(work, seeds):
        parts.append(part)
        if len(parts) % 100 == 0:
            print("%d donnes, %.0f s" % (len(parts) * BLOCK, time.time() - start), flush=True)
    print("=== %s graine %d : %d donnes en %.0f s ===" % (a.mode.upper(), a.seed, len(parts) * BLOCK, time.time() - start))
    if a.raw and a.mode == "humain":
        save_raw(a.raw, parts)
    (report_variants if a.mode == "variantes" else report_human)(parts)
    print("FREE_BID_TABLE_DONE")


if __name__ == "__main__":
    main()
