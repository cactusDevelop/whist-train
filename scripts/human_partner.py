"""Pourquoi l'IA d'enchere libre rate ses emballages avec un humain simule ? Mesure (cloud), sans entrainement. Criteres ecrits avant
lancement : docs/mesures/emballage-humain-20261229.md.

Memes donnes que scripts/free_bid_table.py --mode humain (bras bots et IA identiques), avec en plus :
  partenaire bot : l'IA qui emballe la proposition de l'humain, ou deja liee a lui dans un emballage, annonce comme le bot du jeu ;
  sans parole : l'IA ne passe jamais parole a l'humain, elle se couche ;
  bots plafond 9, IA plafond 9 : l'humain ne monte jamais au-dela de 9 (les profils joueur_* montent a 11, les bots a 9).
--detail, a la place de sans parole et IA plafond 9 :
  entree bot : seulement la decision d'emballer l'humain ; montee bot : seulement les annonces une fois lie a lui ;
  partenaire bot plafond 9 : les deux corrections ensemble.
--libre : l'humain garde les regles du profil pour entrer, mais ses montees en emballage sont tirees par l'IA libre (« montee libre »).
Pour chaque emballage joue avec l'humain : qui a fixe le niveau, et au-dessus de quel contrat.

Usage : python -u scripts/human_partner.py --state free_bid.pt --deals 100000 --seed 1 --raw partenaire_1.csv.gz
"""

import argparse
import collections
import csv
import gzip
import multiprocessing as mp
import random
import sys
import time

sys.path.insert(0, ".")

import torch

from agents import expert_bot
from engine.bidding import ACTION_PASS, bid_action_to_dict
from engine.cards import NUM_PLAYERS
from scripts import ai_insights as game_ai
from scripts.eval_vs_random import declarer_successes
from scripts.expert_bid_ab import load_game_ai
from scripts.free_bid_table import BLOCK, HUMANS, SEED, STATE, Player, block_deals, line, play, rate, role_of
from scripts.train_free_bid import auction, bot_action, bot_bid, load, next_pack, same_auction, warm_net

CAP = 9
ARMS = ("bots", "IA", "partenaire bot", "sans parole", "bots plafond 9", "IA plafond 9")
DETAIL = ("bots", "IA", "partenaire bot", "entree bot", "montee bot", "bots plafond 9", "partenaire bot plafond 9")
CAPPED, FREE = " plafond 9", " montee libre"
LIBRE = ("bots", "IA", "bots" + FREE, "IA" + FREE, "partenaire bot" + FREE, "entree bot" + FREE)


def suffix(arm):
    return next((x for x in (CAPPED, FREE) if arm.endswith(x)), "")


def tied(b, seat, human):
    """L'emballage qui lie ce siege a l'humain, ou None."""
    ci = b.lie_contract_index[seat]
    c = None if ci == -1 else b.contracts[ci]
    return c if c is not None and c["type"] == "emballage" and human in (c["declarer"], c["partner"]) else None


def packs(b, action, human):
    info = bid_action_to_dict(action)
    return info["action"] == "emballer" and b.pending_proposals.get(info["suit"]) == human


def bot_partner(human, hands, entry=True, after=True):
    def override(b, seat, mask, action):
        lie = tied(b, seat, human)
        if lie is None and b.lie_contract_index[seat] != -1 or human not in b.pending_proposals.values() and lie is None:
            return action
        if not (entry if lie is None else after):
            return action
        bot = bot_action(b, seat, bot_bid(b, seat, hands[seat]), mask)
        return bot if bot is not None and (lie is not None or packs(b, action, human) or packs(b, bot, human)) else action
    return override


def no_parole(human, hands):
    def override(b, seat, mask, action):
        lie = tied(b, seat, human)
        stop = lie is not None and lie["declarer"] == human and bid_action_to_dict(action)["action"] == "pass_parole"
        return ACTION_PASS if stop and mask[ACTION_PASS] else action
    return override


HOOKS = {"partenaire bot": bot_partner, "sans parole": no_parole, "entree bot": lambda human, hands: bot_partner(human, hands, after=False),
         "montee bot": lambda human, hands: bot_partner(human, hands, entry=False)}


def author(trace, contract, human):
    """Qui a fixe le niveau joue : derniere annonce des deux partenaires qui n'est ni passe ni passe parole. -> (humain ou partenaire,
    entree ou montee, contrat en tete juste avant)"""
    for seat, choice, top in reversed(trace):
        if seat not in (contract["declarer"], contract["partner"]):
            continue
        kind = "raise" if isinstance(choice, tuple) else bid_action_to_dict(choice)["action"]
        if kind in ("raise", "emballer"):
            return "humain" if seat == human else "partenaire", "montee" if kind == "raise" else "entree", game_ai.contract_key(top) if top else "rien"
    raise AssertionError("niveau sans auteur")


def block(seed):
    source, rng = block_deals(seed)
    item = next(source)
    out = []
    for _ in range(BLOCK):
        hands, dealer, trou = item
        seat, draw = rng.randrange(NUM_PLAYERS), rng.randrange(2 ** 31)
        ai = {s: STATE["telle quelle"] for s in range(NUM_PLAYERS) if s != seat}
        for profile in HUMANS:
            params, played, rows = expert_bot.PROFILES[profile], [], {}
            for arm in STATE["arms"]:
                capped, free = arm.endswith(CAPPED), arm.removesuffix(suffix(arm))
                if capped and "RAISE_CAP" not in params:  # deja a 9
                    rows[arm] = rows[free]
                    continue
                human, trace = (seat, {**params, "RAISE_CAP": CAP} if capped else params), []
                if arm.endswith(FREE):
                    human += (STATE["telle quelle"],)
                hook = HOOKS.get(free)
                torch.manual_seed(draw)
                b = auction({} if arm.startswith("bots") else ai, hands, dealer, trou, human=human, trace=trace, override=hook and hook(seat, hands))
                twin = next((x for x in played if x[0] == capped and same_auction(x[1], b)), None)
                if twin is None:
                    twin = (capped, b, *play(b, hands, dealer, human))
                    played.append(twin)
                _, _, pts, game, decl = twin
                if arm == "bots" and profile == HUMANS[0]:
                    follow = next_pack(b, game, dealer)
                c = None if b.general_pass else b.locked_contract
                role = role_of(b, seat, decl)
                rows[arm] = {"pts": pts, "contrat": "redonne" if c is None else game_ai.contract_key(c), "decl": decl, "role": role,
                             "ok": [] if c is None else declarer_successes(c, game, decl), "propose": any(b.bid_summary[seat]["proposed"]),
                             "auteur": author(trace, c, seat) if role else ("", "", "")}
            out.append((profile, seed, seat, rows))
        item = source.send(follow)
    return out


def success(rows, arm):
    ok = [o for r in rows if r[3][arm]["role"] for o in r[3][arm]["ok"]]
    return 100.0 * sum(ok) / max(1, len(ok)), len(ok)


def criteria(rows, base, arm):
    """Criteres 2.1 et 2.2 de docs/mesures/table-ia-libre-20261228.md, ce bras contre son bras de bots."""
    diff = [(r[1], r[3][arm]["pts"][r[2]] - r[3][base]["pts"][r[2]]) for r in rows]
    line("%s - %s : points de l'humain par donne" % (arm, base), diff)
    line("    2.1 il propose dans le bras %s" % base, [d for d, r in zip(diff, rows) if r[3][base]["propose"]])
    (p, n), (q, m) = success(rows, base), success(rows, arm)
    print("      2.2 emballages reussis avec lui : %.1f %% (n %d) -> %.1f %% (n %d), %+.1f points de %%" % (p, n, q, m, q - p))


def report(rows):
    arms = tuple(rows[0][3])
    for profile in HUMANS:
        mine = [r for r in rows if r[0] == profile]
        print("=== %s (%d donnes) ===" % (profile, len(mine)))
        capped = "RAISE_CAP" in expert_bot.PROFILES[profile]
        for arm in arms:
            if not arm.startswith("bots") and (capped or not arm.endswith(CAPPED)):
                criteria(mine, "bots" + suffix(arm), arm)
        for arm in arms:
            ref = "IA" + suffix(arm)
            if arm.removesuffix(suffix(arm)) not in HOOKS or ref not in arms:
                continue
            other = [r for r in mine if r[3][arm] is not r[3][ref] and (r[3][arm]["contrat"], r[3][arm]["decl"], r[3][arm]["pts"]) != (
                r[3][ref]["contrat"], r[3][ref]["decl"], r[3][ref]["pts"])]
            print("  %s contre %s : contrat ou points differents sur %.1f %% des donnes" % (arm, ref, 100.0 * len(other) / len(mine)))
            line("    ces donnes, points de l'humain", [(r[1], r[3][arm]["pts"][r[2]] - r[3][ref]["pts"][r[2]]) for r in other])
        for arm in [x for x in arms if x in ("bots", "IA", "bots" + FREE, "IA" + FREE)]:
            for role in ("proposeur", "emballeur"):
                high = [r for r in mine if r[3][arm]["role"] == role and int(r[3][arm]["contrat"].split("-")[1]) >= 10]
                print("  %s, humain %s, joue a 10 ou plus (n %d) : qui a fixe le niveau" % (arm, role, len(high)))
                by = collections.defaultdict(list)
                for r in high:
                    by[r[3][arm]["auteur"][:2]].append(r)
                for k, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
                    over = collections.Counter(r[3][arm]["auteur"][2] for r in v).most_common(3)
                    print("    %-10s %-7s %5.1f %%, reussis %s, points de l'humain %+.2f ; au-dessus de %s" % (
                        *k, 100.0 * len(v) / len(high), rate([o for r in v for o in r[3][arm]["ok"]]),
                        sum(r[3][arm]["pts"][r[2]] for r in v) / len(v), ", ".join("%s %d" % x for x in over)))


def save(path, rows):
    with gzip.open(path, "wt", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["bloc", "donne", "profil", "siege", "bras", "pts0", "pts1", "pts2", "pts3", "contrat", "declarants", "reussi", "propose", "role",
                    "auteur", "facon", "dessus"])
        for i, (profile, seed, seat, arms) in enumerate(rows):
            for arm, x in arms.items():
                w.writerow([seed, i // len(HUMANS) % BLOCK, profile, seat, arm, *x["pts"], x["contrat"], "".join(map(str, sorted(x["decl"]))),
                            "".join(str(int(o)) for o in x["ok"]), int(x["propose"]), x["role"], *x["auteur"]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", help="sans : depart chaud, essai du script")
    p.add_argument("--deals", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--first", type=int, default=0, help="premiere donne : decouper une graine en runs paralleles")
    p.add_argument("--raw", help="fichier .csv.gz, une ligne par donne, profil et bras")
    p.add_argument("--detail", action="store_true")
    p.add_argument("--libre", action="store_true")
    a = p.parse_args()
    STATE["arms"] = LIBRE if a.libre else DETAIL if a.detail else ARMS
    load_game_ai(a.weights)
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    state = torch.load(a.state, map_location="cpu")["net"] if a.state else warm_net().state_dict()
    STATE["telle quelle"] = Player(load(state), 1.0)
    seeds = [SEED + 500_000_000 + a.seed * 10_000_000 + a.first // BLOCK + i for i in range(a.deals // BLOCK)]  # memes donnes que free_bid_table
    start, rows = time.time(), []
    pool = mp.get_context("fork").Pool(a.workers) if a.workers > 1 else None
    for i, part in enumerate(pool.imap(block, seeds) if pool else map(block, seeds), 1):
        rows += part
        if i % 100 == 0:
            print("%d donnes, %.0f s" % (i * BLOCK, time.time() - start), flush=True)
    print("=== PARTENAIRE graine %d : %d donnes en %.0f s ===" % (a.seed, len(seeds) * BLOCK, time.time() - start))
    if a.raw:
        save(a.raw, rows)
    report(rows)
    print("HUMAN_PARTNER_DONE")


if __name__ == "__main__":
    main()
