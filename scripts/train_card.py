"""Entrainement des roles condamnes au banc de fautes (docs/mesures/banc-fautes-20261231.md) : un correcteur par role (agents/card_corrector.py).

Professeur = simulation de scripts/card_blunders.py : mondes tires selon les renonces ET les annonces, deux suites, vrais points du siege.
Toutes les cartes legales sont notees sur les memes mondes : entame, carte fournie, defausse, 1er pli compris.

1. --make : notes de positions (plusieurs runs en parallele).   python -u scripts/train_card.py --make notes.npz --state tour8.pt --only solo:decl --part 1
2. --fit  : apprend, regle le seuil et juge sur trois groupes de donnes DISTINCTS. python scripts/train_card.py --fit notes_*.npz --out correcteur.pt
3. --duel : avec ou sans correcteur sur les memes donnes jamais vues. python -u scripts/train_card.py --duel correcteur.pt --state tour8.pt --part 1
"""

import argparse
import collections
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
from engine.cards import NUM_CARDS, NUM_PLAYERS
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


def fit_role(d, epochs=60, patience=8, seed=1):
    """d : tableaux d'un seul role. -> (reseau, seuil ou None, bilan du groupe de jugement)"""
    torch.manual_seed(seed)
    group = np.array([random.Random(int(x)).random() for x in d["donne"]])  # toute une donne dans le meme groupe
    parts = [np.flatnonzero(s) for s in (group < 0.8, (group >= 0.8) & (group < 0.9), group >= 0.9)]
    x, mask = torch.from_numpy(d["x"].astype(np.float32)), torch.from_numpy(d["mask"])
    base, gain = torch.from_numpy(d["base"].astype(np.int64)), torch.from_numpy(d["gain"])
    weight = torch.from_numpy(np.minimum(1.0, d["ess"] / MIN_ESS).astype(np.float32))
    net = cc.new_net()
    torch.nn.init.zeros_(net.policy_head.weight), torch.nn.init.zeros_(net.policy_head.bias)  # depart : aucune correction
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)

    def loss(i):
        out = net(x[i])[0]
        err = (out - out.gather(1, base[i][:, None]) - gain[i] / cc.SCALE) ** 2 * mask[i]
        return (err.sum(1) / mask[i].sum(1) * weight[i]).sum() / weight[i].sum()

    learn, tune, judge = (torch.from_numpy(p) for p in parts)
    best, state, wait = float("inf"), None, 0
    for _ in range(epochs):
        for i in learn[torch.randperm(len(learn))].split(256):
            opt.zero_grad()
            loss(i).backward()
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
            card = chosen(cc.gains(net, x[i], mask[i], base[i]), base[i], threshold)
        pick_ = lambda t: t[i].gather(1, card[:, None])[:, 0].numpy()
        return pick_(gain), pick_(torch.from_numpy(d["reussite"])), float((card != base[i]).float().mean()), d["donne"][i.numpy()]

    low = {}
    for t in THRESHOLDS:
        g, _, _, groups = result(tune, t)
        mean, se = mean_se(g, groups)
        low[t] = mean - se
    threshold = max(low, key=low.get)
    g, s, changed, groups = result(judge, threshold)
    return net, threshold if low[threshold] > 0 else None, {"n": len(judge), "points": mean_se(g, groups), "reussite": mean_se(s, groups), "change": changed}


def fit(a):
    parts = [np.load(p) for p in a.fit]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    show(d)
    out = {}
    for i, role in enumerate(ROLES):
        mine = d["role"] == i
        if not mine.any():
            continue
        net, threshold, r = fit_role({k: v[mine] for k, v in d.items()})
        print("%s, %d positions jamais vues : %+.3f +- %.3f points par decision, reussite %+.3f +- %.3f %%, %.1f %% de cartes changees, seuil %s" % (
            role, r["n"], r["points"][0], 2 * r["points"][1], 100 * r["reussite"][0], 200 * r["reussite"][1], 100 * r["change"], threshold))
        if threshold is not None:
            out[role] = {"net": net.state_dict(), "seuil": threshold}
    torch.save(out, a.out)
    print("TRAIN_CARD_DONE")


def play(hands, dealer, b, camp, part):
    """La donne jouee comme en jeu, le camp etudie corrige ou non. -> (points moyens du camp, cartes changees)"""
    contract = b.locked_contract
    kind, decl = declarer_role_and_seats(contract)
    game, changed = dispatch_play_phase2(contract, [list(h) for h in hands], dealer, b.bid_summary, True), 0
    mine = [s for s in range(NUM_PLAYERS) if (s in decl) == (camp == "decl")]
    while not game.done:
        seat = game.turn
        card = base = cb.game_card(game, contract)
        if part is not None and seat in mine and not getattr(game, "pending_discards", None):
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
                new, changed = play(hands, dealer, b, camp, part)
                rows.append((decl_role + ":" + camp, table, new - play(hands, dealer, b, camp, None)[0] if changed else 0.0, changed > 0))
    return rows


def duel(a):
    STATE["correcteur"] = cc.load(a.duel)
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
    make(a) if a.make else duel(a)


if __name__ == "__main__":
    main()
