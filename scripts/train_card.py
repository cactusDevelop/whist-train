"""Entrainement des roles condamnes au banc de fautes (docs/mesures/banc-fautes-20261231.md) : un correcteur par role (agents/card_corrector.py).

Professeur = simulation de scripts/card_blunders.py : mondes tires selon les renonces ET les annonces, deux suites, vrais points du siege.
Toutes les cartes legales sont notees sur les memes mondes : entame, carte fournie, defausse, 1er pli compris.

1. --make : notes de positions (plusieurs runs en parallele).   python -u scripts/train_card.py --make notes.npz --state tour8.pt --only solo:decl --part 1
2. --fit  : apprend, regle le seuil et juge sur trois groupes de donnes DISTINCTS. python scripts/train_card.py --fit notes_*.npz --out correcteur.pt
3. --duel : avec ou sans correcteur sur les memes donnes jamais vues. python -u scripts/train_card.py --duel correcteur.pt --state tour8.pt --part 1
4. --quality : 400 ou 1 200 mondes candidats, lequel approche le mieux une reference a beaucoup de mondes ? Meme options que --make.
"""

import argparse
import collections
import itertools
import math
import multiprocessing as mp
import os
import random
import sys
import time

sys.path.insert(0, ".")

import numpy as np
import torch

from agents import card_corrector as cc
from engine.bidding import Bidding
from engine.cards import NUM_CARDS, NUM_PLAYERS, NUM_SUITS
from engine.observation import _OFF, BID_SEAT_DIM, OBS_DIM
from scripts import ai_insights
from scripts import bid_margin as m
from scripts import card_blunders as cb
from scripts import train_free_bid
from scripts.expert_bid_ab import load_game_ai
from scripts.train import declarer_role_and_seats, dispatch_play_phase2, real_points_by_seat
from scripts.train_free_bid import deals, load, next_pack, warm_net

ROLES = ("solo:decl", "emballage:decl", "misere_etalee:def")
SEED, DUEL_SEED = 3_300_000_000, 3_500_000_000  # jamais vues, ni par le banc (3_1xx_xxx_xxx)
BLOCK = 20
KEEP, TRIES = 40, 400  # mondes gardes, mondes candidats
PER_DEAL = {"solo:decl": 4, "emballage:decl": 2, "misere_etalee:def": 6}  # plus pour les contrats rares
LEAD_WEIGHT, FIRST_WEIGHT = 3, 3  # les fautes sont surtout a l'entame ; 1er pli, 1 pli sur 13
MIN_ESS = 30.0
QUALITY = {"400 candidats": (40, 400), "1200 candidats": (40, 1200), "reference": (300, 12000)}  # (KEEP, TRIES)
WARM = {"solo:decl": "solitaire", "emballage:decl": "emballage", "misere_etalee:def": "libre_defenseur"}  # reseaux du depart chaud
THRESHOLDS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # points
STATE = {}  # herite par fork


def contracts(seed, size):
    """Donnes a la suite, une sur deux annoncee par les Coriaces. -> (table, mains, donneur, enchere, journal, reseaux)."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    source = deals(rng)
    item = next(source)
    for k in range(size):
        if time.time() > STATE["fin"]:
            return
        hands, dealer, trou = item
        table, log = ("Coriaces", "bots")[k % 2], []
        nets = {s: STATE["net"] for s in range(NUM_PLAYERS)} if table == "Coriaces" else {}
        b = train_free_bid.auction(nets, hands, dealer, trou) if trou is not None else m.finish(Bidding(dealer), hands, nets, log)
        if trou is None and not b.general_pass:
            yield table, hands, dealer, b, log, nets
        item = source.send(next_pack(b, m.points(b, hands, dealer)[1], dealer))


def pick(spots, k, rng):
    """k positions distinctes, entames et 1er pli plus souvent."""
    pool = [(spot, seat) for group in spots.values() for spot, seat in group]
    weight = lambda x: (1 if x[0].current_trick else LEAD_WEIGHT) * (FIRST_WEIGHT if x[0].trick_count == 0 else 1)
    return sorted(pool, key=lambda x: rng.random() ** (1 / weight(x)), reverse=True)[:k]


def grade(spot, seat, contract, decl, camp, log, nets, rng):
    """Une ligne : gain en points et en reussite de chaque carte legale sur la carte du jeu, memes mondes."""
    base = cb.game_card(spot, contract)
    legal = [c for c, ok in enumerate(spot.legal_action_mask(seat)) if ok]
    sample, _ = cb.worlds(spot, seat, log, nets, KEEP, TRIES, rng)
    wins, points = cb.values(spot, contract, decl, legal, sample, camp, rng)
    gain, success, mask = np.zeros(NUM_CARDS, np.float32), np.zeros(NUM_CARDS, np.float32), np.zeros(NUM_CARDS, bool)
    for c in legal:
        mask[c] = True
        gain[c] = points[c] - points[base]
        success[c] = sum(sum(v[c]) - sum(v[base]) for v in wins.values()) / len(sample) / len(wins)
    return {"x": cc.inputs(spot, seat, base).astype(np.float16), "mask": mask, "base": base, "gain": gain, "reussite": success,
            "ess": cb.effective(sample), "pli": spot.trick_count + 1, "position": len(spot.current_trick) + 1,
            "fournit": any(c // 13 == spot.current_trick[0][1] // 13 for c in spot.hands[seat]) if spot.current_trick else False}


def make_block(seed):
    rng, rows, seen = random.Random(seed + 1), [], collections.Counter()
    for k, (table, hands, dealer, b, log, nets) in enumerate(contracts(seed, BLOCK)):
        contract = b.locked_contract
        decl = declarer_role_and_seats(contract)[1]
        for camp in ("decl", "def"):
            role = cb.role_name(contract) + ":" + camp
            if role not in STATE["roles"]:
                continue
            seen[role] += 1
            t = time.time()
            _, spots = cb.play_through(hands, dealer, b, camp, rng)
            for spot, seat in pick(spots, PER_DEAL[role], rng):
                row = grade(spot, seat, contract, decl, camp, log, nets, rng)
                rows.append({"role": ROLES.index(role), "donne": seed * BLOCK + k, "coriaces": table == "Coriaces", **row})
            seen["secondes"] += time.time() - t
    return rows, seen


def save(rows, path):
    with open(path + ".tmp", "wb") as f:
        np.savez_compressed(f, **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    os.replace(path + ".tmp", path)


def show(d):
    """Compteurs demandes avant tout entrainement : chaque sorte de decision est-elle bien la ?"""
    for i, role in enumerate(ROLES):
        mine = d["role"] == i
        if not mine.any():
            continue
        g = np.where(d["mask"], d["gain"], -np.inf)[mine].max(1)
        ok = d["ess"][mine] >= MIN_ESS
        print("%s : %d positions, %d donnes ; 1er pli %d, entame %d, carte fournie %d, autre %d ; Coriaces %d ; ess >= %d : %d" % (
            role, mine.sum(), len(set(d["donne"][mine])), (d["pli"][mine] == 1).sum(), (d["position"][mine] == 1).sum(), d["fournit"][mine].sum(),
            ((d["position"][mine] > 1) & ~d["fournit"][mine]).sum(), d["coriaces"][mine].sum(), MIN_ESS, ok.sum()))
        print("    meilleure carte simulee, gain median %.2f ; au moins 2 points : %.1f %% (bruit compris)" % (np.median(g), 100 * (g >= 2).mean()))


def make(a):
    rows, seen, start, saved = [], collections.Counter(), time.time(), time.time()
    seeds = iter(range(SEED + a.part * 1_000_000, SEED + (a.part + 1) * 1_000_000))
    with mp.get_context("fork").Pool(a.workers) as pool:
        while time.time() < STATE["fin"]:
            batch = [next(seeds) for _ in range(16 * a.workers)]
            for part, n in pool.imap_unordered(make_block, batch):
                rows += part
                seen.update(n)
                if rows and time.time() - saved > 600:
                    save(rows, a.make)
                    saved = time.time()
                    print("%.0f s : %d positions" % (saved - start, len(rows)), flush=True)
    print("donnes jouees par role :", dict(seen))
    if rows:
        save(rows, a.make)
        print("%.2f s de calcul par position" % (seen["secondes"] / len(rows)))
        show(np.load(a.make))
    print("TRAIN_CARD_DONE")


def quality_block(seed):
    """Memes positions, deux reglages et une reference. -> [(role, reglage, erreur quadratique moyenne par carte, perte du choix, secondes)]"""
    global KEEP, TRIES
    rng, rows, usual = random.Random(seed + 2), [], (KEEP, TRIES)
    for table, hands, dealer, b, log, nets in contracts(seed, BLOCK):
        contract = b.locked_contract
        decl = declarer_role_and_seats(contract)[1]
        for camp in ("decl", "def"):
            role = cb.role_name(contract) + ":" + camp
            if role not in STATE["roles"]:
                continue
            for spot, seat in pick(cb.play_through(hands, dealer, b, camp, rng)[1], 1, rng):
                got = {}
                for name, (KEEP, TRIES) in QUALITY.items():
                    t = time.time()
                    got[name] = grade(spot, seat, contract, decl, camp, log, nets, rng)["gain"], time.time() - t
                true = got["reference"][0]
                legal = [c for c, ok in enumerate(spot.legal_action_mask(seat)) if ok]
                for name, (g, seconds) in got.items():
                    rows.append((role, name, float(np.mean((g[legal] - true[legal]) ** 2)), float(true[legal].max() - true[legal[int(np.argmax(g[legal]))]]), seconds))
    KEEP, TRIES = usual
    return rows


def quality(a):
    rows, seeds = [], iter(range(SEED + a.part * 1_000_000, SEED + (a.part + 1) * 1_000_000))
    with mp.get_context("fork").Pool(a.workers) as pool:
        while time.time() < STATE["fin"]:
            for part in pool.imap_unordered(quality_block, [next(seeds) for _ in range(4 * a.workers)]):
                rows += part
    for role in sorted({r[0] for r in rows}):
        for name in QUALITY:
            x = np.array([r[2:] for r in rows if r[:2] == (role, name)])
            mse, regret, seconds = x.mean(0)
            print("%-18s %-16s %5d positions : erreur %.2f +- %.2f points2, choix perd %.3f +- %.3f points, %.2f s ; erreur x secondes %.1f" % (
                role, name, len(x), mse, 2 * x[:, 0].std() / len(x) ** 0.5, regret, 2 * x[:, 1].std() / len(x) ** 0.5, seconds, mse * seconds))
    print("TRAIN_CARD_DONE")


def mean_se(values, groups):
    """Moyenne et erreur type, une donne = un tirage."""
    n, total = len(values), collections.Counter()
    mean = float(np.mean(values))
    for v, g in zip(values, groups):
        total[int(g)] += v - mean
    return mean, math.sqrt(sum(x * x for x in total.values())) / n


def chosen(g, base, threshold):
    best = g.max(1)
    return torch.where(best.values > threshold, best.indices, base)


def recolour(perm):
    """Indices i tels que x[:, i] est l'entree de la meme position, couleur s devenue perm[s] ; puis les memes pour les cartes.
    Approche : la plus haute annonce de chaque siege (« rang max ») depend de la couleur et n'est pas changee."""
    suits, cards = np.argsort(perm), np.concatenate([np.arange(13) + 13 * s for s in np.argsort(perm)])
    index, o = np.arange(cc.INPUT_DIM), _OFF
    for start in [o[k] + NUM_CARDS * r for k, n in (("A", 1), ("B", 4), ("C", 4), ("D", 4), ("E", 1), ("F", 4), ("G", 1)) for r in range(n)] + [o["N"] + 5, OBS_DIM]:
        index[start:start + NUM_CARDS] = start + cards
    for start in [o["Htr"]] + [o["Ls"] + r * BID_SEAT_DIM + k * NUM_SUITS for r in range(NUM_PLAYERS) for k in (0, 1)] + [o["O"] + r * NUM_SUITS for r in range(NUM_PLAYERS)]:
        index[start:start + NUM_SUITS] = start + suits
    return torch.from_numpy(index), torch.from_numpy(cards)


def start_net(warm):
    """Aucune correction au depart. warm : reseau de carte existant, dont on garde les couches cachees."""
    net = cc.new_net()
    if warm is not None:
        sd = {k: v.clone() for k, v in warm.state_dict().items()}
        sd["trunk.0.weight"] = torch.cat([sd["trunk.0.weight"], torch.zeros(len(sd["trunk.0.weight"]), NUM_CARDS)], dim=1)
        net.load_state_dict(sd)
    torch.nn.init.zeros_(net.policy_head.weight), torch.nn.init.zeros_(net.policy_head.bias)
    return net


def fit_role(d, epochs=60, patience=8, seed=1, warm=None, colours=False, share=1.0):
    """d : tableaux d'un seul role. share : part des donnes d'apprentissage utilisees.
    -> (reseau, seuil ou None, bilan du groupe de jugement, avec la perte du groupe de reglage)"""
    torch.manual_seed(seed)
    group = np.array([random.Random(int(x)).random() for x in d["donne"]])  # toute une donne dans le meme groupe
    parts = [np.flatnonzero(s) for s in (group < 0.8 * share, (group >= 0.8) & (group < 0.9), group >= 0.9)]
    x, mask = torch.from_numpy(d["x"]), torch.from_numpy(d["mask"])
    base, gain = torch.from_numpy(d["base"].astype(np.int64)), torch.from_numpy(d["gain"])
    weight = torch.from_numpy(np.minimum(1.0, d["ess"] / MIN_ESS).astype(np.float32))
    net = start_net(warm)
    turns = [recolour(p) for p in itertools.permutations(range(NUM_SUITS))]
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)

    def loss(i, turn=None):
        xi, mi, gi, bi = x[i].float(), mask[i], gain[i], base[i]
        if turn is not None:
            index, cards = turn
            xi, mi, gi, bi = xi[:, index], mi[:, cards], gi[:, cards], torch.argsort(cards)[bi]
        out = net(xi)[0]
        err = (out - out.gather(1, bi[:, None]) - gi / cc.SCALE) ** 2 * mi
        return (err.sum(1) / mi.sum(1) * weight[i]).sum() / weight[i].sum()

    learn, tune, judge = (torch.from_numpy(p) for p in parts)
    best, state, wait = float("inf"), None, 0
    for _ in range(epochs):
        for i in learn[torch.randperm(len(learn))].split(256):
            opt.zero_grad()
            loss(i, turns[int(torch.randint(len(turns), ()))] if colours else None).backward()
            opt.step()
        with torch.no_grad():
            now = float(loss(tune))
        if now < best:
            best, state, wait = now, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait == patience:
                break
    net.load_state_dict(state)

    def result(i, threshold):
        with torch.no_grad():
            card = chosen(cc.gains(net, x[i].float(), mask[i], base[i]), base[i], threshold)
        pick_ = lambda t: t[i].gather(1, card[:, None])[:, 0].numpy()
        return pick_(gain), pick_(torch.from_numpy(d["reussite"])), float((card != base[i]).float().mean()), d["donne"][i.numpy()]

    low = {}
    for t in THRESHOLDS:
        g, _, _, groups = result(tune, t)
        mean, se = mean_se(g, groups)
        low[t] = mean - se
    threshold = max(low, key=low.get)
    g, s, changed, groups = result(judge, threshold)
    return net, threshold if low[threshold] > 0 else None, {"n": len(judge), "points": mean_se(g, groups), "reussite": mean_se(s, groups), "change": changed, "perte": best}


def best_fit(job):
    """Un role : choisit le depart et les couleurs sur le groupe de REGLAGE, puis courbe d'apprentissage."""
    role, d, warm = job
    lines, tried = [], {}
    for name, options in (("hasard", {}), ("chaud", {"warm": warm}), ("hasard + couleurs", {"colours": True}), ("chaud + couleurs", {"warm": warm, "colours": True})):
        tried[name] = (options,) + fit_role(d, **options)
        lines.append("    %-18s perte de reglage %.5f" % (name, tried[name][3]["perte"]))
    name = min(tried, key=lambda k: tried[k][3]["perte"])
    options, net, threshold, r = tried[name]
    lines.append("    choisi : " + name)
    for share in (0.25, 0.5):
        q = fit_role(d, share=share, **options)[2]
        lines.append("    %3.0f %% des notes : perte de reglage %.5f, jugement %+.3f +- %.3f points" % (100 * share, q["perte"], q["points"][0], 2 * q["points"][1]))
    lines.append("    100 %% des notes : perte de reglage %.5f, jugement %+.3f +- %.3f points" % (r["perte"], r["points"][0], 2 * r["points"][1]))
    return role, {k: v.clone() for k, v in net.state_dict().items()}, threshold, r, lines


def fit(a):
    wanted, parts = [ROLES.index(r) for r in a.only.split(",")], []
    for path in a.fit:  # seulement les roles demandes : toutes les notes ne tiennent plus en memoire
        with np.load(path) as p:
            mine = np.isin(p["role"], wanted)
            parts.append({k: p[k][mine] for k in p.files})
    d = {k: np.concatenate([p.pop(k) for p in parts]) for k in list(parts[0])}
    show(d)
    out, jobs = {}, []
    for i, role in enumerate(ROLES):
        mine = d["role"] == i
        if mine.any():
            jobs.append((role, {k: v[mine] for k, v in d.items()}, ai_insights.load_role(a.weights, WARM[role], OBS_DIM)))
    del d
    for role, state, threshold, r, lines in map(best_fit, jobs):
        print("\n".join([role] + lines))
        print("%s, %d positions jamais vues : %+.3f +- %.3f points par decision, reussite %+.3f +- %.3f %%, %.1f %% de cartes changees, seuil %s" % (
            role, r["n"], r["points"][0], 2 * r["points"][1], 100 * r["reussite"][0], 200 * r["reussite"][1], 100 * r["change"], threshold))
        if threshold is not None:
            out[role] = {"net": state, "seuil": threshold}
    torch.save(out, a.out)
    print("TRAIN_CARD_DONE")


def play(hands, dealer, b, camp, part, partner=None):
    """La donne jouee comme en jeu, le camp etudie corrige ou non. partner : (siege, graine) d'un partenaire jamais
    corrige, qui joue comme en jeu avec SLIP_CARD de cartes au hasard, le meme hasard d'un bras a l'autre. -> (points moyens du camp, cartes changees)"""
    contract = b.locked_contract
    kind, decl = declarer_role_and_seats(contract)
    game, changed = dispatch_play_phase2(contract, [list(h) for h in hands], dealer, b.bid_summary, True), 0
    mine = [s for s in range(NUM_PLAYERS) if (s in decl) == (camp == "decl")]
    while not game.done:
        seat = game.turn
        card = base = cb.game_card(game, contract)
        if partner is not None and seat == partner[0]:
            luck = random.Random(partner[1] + game.trick_count)
            if luck.random() < cb.SLIP_CARD:
                card = base = luck.choice([c for c, ok in enumerate(game.legal_action_mask(seat)) if ok])
        elif part is not None and seat in mine and not getattr(game, "pending_discards", None):
            card = cc.correct(part, game, seat, base)
        changed += card != base
        game.step(seat, card)
    points = real_points_by_seat(kind, game, contract)
    return sum(points[s] for s in mine) / len(mine), changed


def duel_block(seed):
    rows = []
    for k, (table, hands, dealer, b, _, _) in enumerate(contracts(seed, 50)):
        decl_role = cb.role_name(b.locked_contract)
        for camp in ("decl", "def"):
            part = STATE["correcteur"].get(decl_role + ":" + camp)
            if part is not None:
                old = STATE["ancien"].get(decl_role + ":" + camp)
                new, changed = play(hands, dealer, b, camp, part)
                gap = new - play(hands, dealer, b, camp, old)[0] if changed or old else 0.0
                rows.append((decl_role + ":" + camp, table, gap, gap != 0 if old else changed > 0))
                if decl_role == "emballage" and camp == "decl":
                    c = b.locked_contract
                    partner = ((c["declarer"], c["partner"])[k // 2 % 2], seed * 1000 + 20 * k)
                    new, changed = play(hands, dealer, b, camp, part, partner)
                    rows.append(("emballage:seul", table, new - play(hands, dealer, b, camp, None, partner)[0] if changed else 0.0, changed > 0))
    return rows


def duel(a):
    STATE.update(correcteur=cc.load(a.duel), ancien=cc.load(a.old) if a.old else {})
    rows, seeds = [], iter(range(DUEL_SEED + a.part * 1_000_000, DUEL_SEED + (a.part + 1) * 1_000_000))
    with mp.get_context("fork").Pool(a.workers) as pool:
        while time.time() < STATE["fin"]:
            for part in pool.imap_unordered(duel_block, [next(seeds) for _ in range(16 * a.workers)]):
                rows += part
    for role in sorted({r[0] for r in rows}):
        for table in ("Coriaces", "bots", None):
            x = [r for r in rows if r[0] == role and table in (None, r[1])]
            if x:
                mean, se = mean_se([r[2] for r in x], range(len(x)))
                print("%-18s %-8s %7d donnes : %+.4f +- %.4f points par donne, %.1f %% de donnes changees" % (
                    role, table or "ensemble", len(x), mean, 2 * se, 100 * sum(r[3] for r in x) / len(x)))
    print("TRAIN_CARD_DONE")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--make")
    p.add_argument("--fit", nargs="+")
    p.add_argument("--duel")
    p.add_argument("--old", help="--duel : correcteur deja en jeu, joue par l'autre bras (sans : aucun correcteur)")
    p.add_argument("--quality", action="store_true")
    p.add_argument("--out", default="correcteur.pt")
    p.add_argument("--state", help="IA d'enchere des Coriaces ; sans : depart chaud, essai du script")
    p.add_argument("--only", default=",".join(ROLES))
    p.add_argument("--minutes", type=float, default=20)
    p.add_argument("--part", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    a = p.parse_args()
    if a.fit:
        return fit(a)
    fin = time.time() + 60 * a.minutes
    load_game_ai(a.weights)
    train_free_bid.CURRENT_BOTS = True
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)
    STATE.update(net=load(torch.load(a.state, map_location="cpu")["net"] if a.state else warm_net().state_dict()), roles=set(a.only.split(",")), fin=fin)
    assert STATE["roles"] <= set(ROLES), a.only
    m.STATE["shapes"] = m.shape_ratio(sum((m.shape_block(cb.SEED + 900_000_000 + i) for i in range(4)), collections.Counter()))
    make(a) if a.make else quality(a) if a.quality else duel(a)


if __name__ == "__main__":
    main()
