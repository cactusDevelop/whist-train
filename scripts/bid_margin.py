"""Marge restante aux encheres (mesure 3, sans entrainement). Criteres ecrits avant lancement : docs/mesures/marge-encheres-20261228.md.

L'IA libre a un siege, contre 3 bots ou 3 IA. A chacune de ses decisions, ses 3 annonces les plus probables et celle qu'elle a tiree sont
notees sur des mains cachees simulees, ponderees par les annonces entendues : suite de l'enchere et jeu de la carte compris. Puis la VRAIE
donne est rejouee avec chaque annonce notee. Regle jugee : a la premiere decision ou la meilleure annonce simulee depasse celle tiree de
plus de c erreurs types, la prendre, puis redevenir l'IA telle quelle. Le gain est lu sur la vraie donne : ni optimisme du meilleur
des 3, ni confiance dans les mains simulees. Une seule deviation par donne : la recherche complete peut faire mieux.

Usage : python -u scripts/bid_margin.py --state free_bid.pt --table bots --deals 20000 --seed 1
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
from engine.bidding import ACTION_PASS, Bidding
from engine.cards import NUM_PLAYERS, suit_of
from engine.trou import detect_trou
from engine.whisted import is_jeu_blanc
from scripts import train_free_bid
from scripts.expert_bid_ab import load_game_ai
from scripts.free_bid_table import line
from scripts.raise_on_top_ab import points
from scripts.train_free_bid import auction, bot_bid, deals, full_observation, legal_mask, load, next_pack, same_auction, to_apply, warm_net

BLOCK = 100
SEED = 1_281_228_000
TOP = 3
SLIP = 0.05  # poids d'une main ou le bot aurait annonce autre chose : jamais 0, sinon plus aucune main dans les cas rares
RULES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
SHAPE_DEALS = 1000
STATE = {}  # herite par fork


def shape(hand):
    n = [0] * 4
    for c in hand:
        n[suit_of(c)] += 1
    return tuple(sorted(n))


def uniform_shape(s):
    ways = 24
    for k in collections.Counter(s).values():
        ways //= math.factorial(k)
    return ways * math.prod(math.comb(13, x) for x in s) / math.comb(52, 13)


def shape_block(seed):
    """Formes des mains du jeu : le paquet ramasse n'est pas un melange uniforme."""
    count, source = collections.Counter(), deals(random.Random(seed))
    item = next(source)
    for _ in range(SHAPE_DEALS):
        hands, dealer, trou = item
        count.update(map(shape, hands))
        b = auction({}, hands, dealer, trou)
        item = source.send(next_pack(b, points(b, hands, dealer)[1], dealer))
    return count


def shape_ratio(count):
    n = sum(count.values())
    return collections.defaultdict(lambda: 1.0, {s: (k + 20) / (n * uniform_shape(s) + 20) for s, k in count.items()})


def bid(b, seat, hand, net):
    """-> (choix a appliquer, id, probabilites ou None pour un bot)"""
    if net is None or hasattr(net, "choose"):  # bot du jeu, ou joueur a regles (scripts/habit_ceiling.py)
        return bot_bid(b, seat, hand) if net is None else net.choose(b, seat, hand), None, None
    mask = legal_mask(b, seat, hand)
    logits = net(torch.tensor(full_observation(b, seat, hand), dtype=torch.float32).unsqueeze(0))[0].squeeze(0).masked_fill(~mask, -1e9)
    dist = torch.distributions.Categorical(logits=logits)
    action = int(dist.sample())
    return to_apply(b, seat, action), action, dist.probs * mask


def apply(b, seat, choice):
    ok = b.keep_trou(seat) if choice == ACTION_PASS and b.can_keep_trou(seat) else expert_bot.apply_choice(b, seat, choice)
    if not ok:
        raise AssertionError("enchere illegale %r siege %d" % (choice, seat))


def finish(b, hands, nets, log=None):
    """Mene l'enchere b a son terme. log : (enchere avant, siege, choix, id, probabilites) de chaque annonce."""
    while not b.finished:
        seat = b.turn
        choice, action, probs = bid(b, seat, hands[seat], nets.get(seat))
        if log is not None:
            log.append((copy.deepcopy(b), seat, choice, action, probs))
        apply(b, seat, choice)
    return b


def deviate(before, seat, action, hands, nets, draw):
    b = copy.deepcopy(before)
    apply(b, seat, to_apply(b, seat, action))
    torch.manual_seed(draw)
    return finish(b, hands, nets)


def likelihoods(seat, hands, log, nets):
    """Poids de chaque main possible de ce siege : forme de main du jeu x chance d'avoir annonce ce qu'on a entendu de lui.
    -> (poids, le bot annonce-t-il partout pareil)"""
    out, exact = [STATE["shapes"][shape(h)] for h in hands], [True] * len(hands)
    if hasattr(nets.get(seat), "fits"):
        fits = nets[seat].fits(seat, hands, log)
        return [x * sum(f) / len(f) for x, f in zip(out, fits)], [max(f) == 1.0 for f in fits]
    for before, who, choice, action, _ in log:
        if who != seat:
            continue
        net = nets.get(seat)
        if net is None:
            for i, h in enumerate(hands):
                if bot_bid(before, seat, h) != choice:
                    out[i] *= SLIP
                    exact[i] = False
            continue
        masks = torch.stack([legal_mask(before, seat, h) for h in hands])
        obs = torch.tensor([full_observation(before, seat, h) for h in hands], dtype=torch.float32)
        p = torch.softmax(net(obs)[0].masked_fill(~masks, -1e9), 1)[:, action] * masks[:, action]
        for i, x in enumerate(p.tolist()):
            out[i] *= max(x, 1e-4)
    return out, exact


def systematic(weights, keep, rng):
    """keep indices tires en proportion des poids."""
    step = sum(weights) / keep
    at, acc, i, picked = rng.random() * step, weights[0], 0, []
    for _ in range(keep):
        while acc < at and i < len(weights) - 1:
            i += 1
            acc += weights[i]
        picked.append(i)
        at += step
    return picked


def imagine(hand, seat, log, nets, rng, tries, keep):
    """Mains cachees siege par siege, l'annonce la plus rare d'abord : `tries` mains pour lui, 8 pour le suivant par main retenue,
    le reste au dernier. -> (mondes, taille efficace, part des mondes gardes ou tous les bots annoncent pareil)"""
    rest = sorted(set(range(52)) - set(hand))
    others = [s for s in range(NUM_PLAYERS) if s != seat]

    def draw(cards, n):
        return [sorted(rng.sample(cards, 13)) for _ in range(n)]

    rare = {s: sum(likelihoods(s, draw(rest, tries // 8), log, nets)[0]) for s in others}
    first, second, last = sorted(others, key=lambda s: (not any(x[1] == s for x in log), rare[s]))
    a = draw(rest, tries)
    wa, ea = likelihoods(first, a, log, nets)
    chosen = systematic(wa, 2 * keep, rng)
    left = [sorted(set(rest) - set(a[i])) for i in chosen]
    b = [h for cards in left for h in draw(cards, 8)]
    wb, eb = likelihoods(second, b, log, nets)
    picks = [8 * k + systematic(wb[8 * k:8 * k + 8], 1, rng)[0] for k in range(len(chosen))]
    c = [sorted(set(left[k]) - set(b[j])) for k, j in enumerate(picks)]
    wc, ec = likelihoods(last, c, log, nets)
    worlds, weights, exact = [], [], []
    for k, (i, j) in enumerate(zip(chosen, picks)):
        w = {seat: list(hand), first: a[i], second: b[j], last: c[k]}
        w = [w[s] for s in range(NUM_PLAYERS)]
        fits = detect_trou(w) is None and not is_jeu_blanc(w)
        worlds.append(w)
        weights.append(sum(wb[8 * k:8 * k + 8]) * wc[k] * (1.0 if fits else 1e-9))
        exact.append(ea[i] and eb[j] and ec[k])
    picked = systematic(weights, keep, rng)
    return [worlds[i] for i in picked], sum(weights) ** 2 / sum(x * x for x in weights), sum(exact[i] for i in picked) / keep


def study(entry, log, hands, dealer, nets, ref_b, ref, draw, rng):
    """Une decision : ecarts simules et reels de chaque annonce notee avec celle qui a ete tiree."""
    before, seat, _, action, probs = entry
    ranked = [a for a in probs.argsort(descending=True).tolist() if probs[a] > 0][:TOP]
    others = [a for a in ranked if a != action]
    if not others:
        return None
    worlds, ess, exact = imagine(hands[seat], seat, log, nets, rng, STATE["tries"], STATE["keep"])
    gains = {a: [] for a in others}
    for w in worlds:
        seed, played = rng.randrange(2 ** 31), []
        for a in [action] + others:
            b = deviate(before, seat, a, w, nets, seed)
            twin = next((v for x, v in played if same_auction(x, b)), None)
            played.append((b, points(b, w, dealer, seat)[0][seat] if twin is None else twin))
        for a, (_, v) in zip(others, played[1:]):
            gains[a].append(v - played[0][1])
    out, different = [], len({str(w) for w in worlds})  # un monde tire deux fois ne compte qu'une fois dans l'erreur type
    for a, d in gains.items():
        m = sum(d) / len(d)
        se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / different)
        b = deviate(before, seat, a, hands, nets, draw)
        out.append((a, float(probs[a]), m, se, 0.0 if same_auction(b, ref_b) else points(b, hands, dealer, seat)[0][seat] - ref))
    return {"tiree": action, "p": float(probs[action]), "ess": ess, "exact": exact, "notees": out}


def block(seed):
    rng = random.Random(seed)
    source, rows = deals(rng), []
    item = next(source)
    for _ in range(BLOCK):
        hands, dealer, trou = item
        seat, draw = rng.randrange(NUM_PLAYERS), rng.randrange(2 ** 31)
        net = STATE["net"]
        nets = {s: net for s in range(NUM_PLAYERS) if s == seat or STATE["table"] == "IA"}
        torch.manual_seed(draw)
        if trou is not None:  # donnes a Trou non etudiees : comptees 0
            b = auction(nets, hands, dealer, trou)
            rows.append({"bloc": seed, "trou": True, "etapes": []})
        else:
            log = []
            b = finish(Bidding(dealer), hands, nets, log)
        pts, game = points(b, hands, dealer, seat)
        if trou is None:
            think = random.Random(draw)  # a part : la suite des donnes ne depend pas du nombre de mondes
            steps = [study(x, log[:i], hands, dealer, nets, b, pts[seat], draw + i, think) for i, x in enumerate(log) if x[1] == seat]
            rows.append({"bloc": seed, "trou": False, "etapes": [s for s in steps if s]})
        item = source.send(next_pack(b, game, dealer))
    return rows


def first_change(row, rule):
    """-> l'annonce prise a la premiere decision ou la regle change quelque chose, ou None."""
    for step in row["etapes"]:
        pick = rule(step)
        if pick is not None:
            return pick
    return None


def search_rule(c):
    def rule(step):
        a = max(step["notees"], key=lambda x: x[2])
        return a if a[2] > c * a[3] and a[2] > 0 else None
    return rule


def likeliest(step):
    a = max(step["notees"], key=lambda x: x[1])
    return a if a[1] > step["p"] else None


def report(rows):
    steps = [s for r in rows for s in r["etapes"]]
    print("%d donnes dont %d a Trou (comptees 0) ; %d decisions ; taille efficace mediane %.0f ; mondes ou les bots annoncent tous pareil %.0f %%" % (
        len(rows), sum(r["trou"] for r in rows), len(steps), sorted(s["ess"] for s in steps)[len(steps) // 2],
        100 * sum(s["exact"] for s in steps) / len(steps)))
    for name, rule in [("recherche, c = %.1f" % c, search_rule(c)) for c in RULES] + [("la plus probable (T0), premier ecart", likeliest)]:
        picks = [(r["bloc"], first_change(r, rule)) for r in rows]
        line(name, [(b, p[4] if p else 0.0) for b, p in picks])
        changed = [(b, p) for b, p in picks if p]
        if len(changed) > 1:
            line("    donnes changees (%.1f %%), gain reel" % (100 * len(changed) / len(rows)), [(b, p[4]) for b, p in changed])
            line("    donnes changees, gain annonce par la simulation", [(b, p[2]) for b, p in changed])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", help="sans : depart chaud, essai du script")
    p.add_argument("--table", choices=("bots", "IA"), required=True)
    p.add_argument("--deals", type=int, required=True)
    p.add_argument("--minutes", type=float, default=320, help="plus aucun bloc commence apres")
    p.add_argument("--tries", type=int, default=240)
    p.add_argument("--keep", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--current-bots", action="store_true", help="bots actuels du jeu : passe parole, sans reseau d'annonce")
    p.add_argument("--raw", help="fichier .jsonl.gz, une ligne par donne")
    p.add_argument("--corrector", help="correcteur_v2.pt : carte du jeu actuel dans les notes et le match")
    p.add_argument("--expert-defence", nargs="*", default=[], help="contrats defendus par ExpertBot, ex. misere_grande")
    a = p.parse_args()
    start = time.time()
    load_game_ai(a.weights)
    train_free_bid.CURRENT_BOTS = a.current_bots  # avant le fork
    if a.corrector:
        from scripts.after_corrector import use_current_cards  # ici : ce script importe bid_margin
        use_current_cards(a.corrector, a.expert_defence)
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    state = torch.load(a.state, map_location="cpu")["net"] if a.state else warm_net().state_dict()
    STATE.update(net=load(state), table=a.table, tries=a.tries, keep=a.keep)
    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers) as pool:
        STATE["shapes"] = shape_ratio(sum(pool.map(shape_block, [SEED + 900_000_000 + i for i in range(8)]), collections.Counter()))
    print("formes, jeu / melange uniforme :", {"-".join(map(str, s)): round(r, 2) for s, r in sorted(STATE["shapes"].items(), key=lambda x: -uniform_shape(x[0]))[:12]})
    seeds = [SEED + (a.table == "IA") * 500_000_000 + a.seed * 10_000_000 + i for i in range(a.deals // BLOCK)]
    rows = []
    with ctx.Pool(a.workers) as pool:
        for i in range(0, len(seeds), 2 * a.workers):
            if time.time() - start > 60 * a.minutes:
                print("arret au temps limite : %d blocs sur %d" % (i, len(seeds)))
                break
            for part in pool.imap(block, seeds[i:i + 2 * a.workers]):
                rows += part
            print("%d donnes, %.0f s" % (len(rows), time.time() - start), flush=True)
    if a.raw:
        with gzip.open(a.raw, "wt", encoding="utf8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print("=== MARGE table %s graine %d : %d donnes en %.0f s, %d mondes sur %d ===" % (a.table, a.seed, len(rows), time.time() - start, a.keep, a.tries))
    report(rows)
    print("BID_MARGIN_DONE")


if __name__ == "__main__":
    main()
