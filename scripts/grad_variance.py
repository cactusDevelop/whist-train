"""Mesure (cloud), essai 2a : quelle estimation du gradient apprend le plus par minute, a reseau fixe ?
Criteres ecrits avant lancement : docs/mesures/variance-meme-donne-20261227.md.

Sur les memes donnes, aux memes tables qu'a l'entrainement :
  actuelle : toutes les decisions des sieges qui apprennent, une seule fin de donne, avantage de l'entrainement (GAE, tete de valeur) ;
  tirees4  : une decision au hasard, 4 annonces tirees avec remise, chacune moins la moyenne des 3 autres ;
  top3+1   : une decision au hasard, 3 annonces les plus probables + 1 tiree parmi les autres, moins la moyenne ponderee des 3.
Les 2 dernieres rejouent la meme donne : memes cartes, memes tirages par siege et par tour. Cout = variance x secondes par donne.

Usage : python -u scripts/grad_variance.py --state free_bid.pt --minutes 20 --seed 1   (sans --state : depart chaud, essai)
"""

import argparse
import itertools
import math
import multiprocessing as mp
import random
import sys
import time

sys.path.insert(0, ".")

import torch

from agents.bid_ppo import RETURN_SCALE
from agents.network import NEG_INF
from scripts.expert_bid_ab import load_game_ai
from scripts.raise_on_top_ab import points
from scripts.train_free_bid import advantages, auction, deals, load, next_pack, pick_table, same_auction, warm_net

BATCH_DEALS = 64
METHODS = ("actuelle", "tirees4", "top3+1")


class Seat:
    """Un siege joue par le reseau ; hasard fixe par (donne, siege, tour). A son tour `at`, annonce imposee."""

    def __init__(self, net, seat, draw, at=None, action=None):
        self.net, self.seat, self.draw, self.at, self.action, self.turn = net, seat, draw, at, action, -1

    def act(self, obs, mask):
        self.turn += 1
        if self.turn == self.at:
            return self.action, None, None
        logits, value = self.net(obs.unsqueeze(0))
        logp = torch.log_softmax(logits[0].masked_fill(~mask, NEG_INF), 0)
        noise = torch.Generator().manual_seed((self.draw * 4 + self.seat) * 64 + self.turn)
        u = torch.rand(len(logp), generator=noise, dtype=torch.double).clamp(1e-12, 1 - 1e-12)
        action = int((logp - torch.log(-torch.log(u))).masked_fill(~mask, NEG_INF).argmax())
        return action, logp, value[0]


def drawn_weights(pts):
    """Annonces tirees avec remise : poids de grad log pi pour chacune."""
    n = len(pts)
    return [(p - (sum(pts) - p) / (n - 1)) / n for p in pts]


def top_weights(probs, pts, rest_mass, rest_pts):
    """-> poids des annonces les plus probables, poids de l'annonce tiree parmi les autres (None sans autre)."""
    ref = sum(p * r for p, r in zip(probs, pts)) / sum(probs)
    return [p * (r - ref) for p, r in zip(probs, pts)], None if rest_pts is None else rest_mass * (rest_pts - ref)


def one_deal(net, item, rng):
    """-> {methode: ([(obs, mask, annonce, poids)], secondes)}, enchere, partie."""
    hands, dealer, trou = item
    ai, learners = pick_table(rng, net, None)
    draw, steps = rng.randrange(2 ** 40), {s: [] for s in learners}
    t0 = time.perf_counter()
    base = auction({s: Seat(net, s, draw) for s in ai}, hands, dealer, trou, steps)
    pts, game = points(base, hands, dealer)
    shared = time.perf_counter() - t0
    out = {"actuelle": ([], shared)}
    for s in learners:
        values = [float(st[4]) * RETURN_SCALE for st in steps[s]]
        ends = [i == len(values) - 1 for i in range(len(values))]
        for st, adv in zip(steps[s], advantages([pts[s]] * len(values), ends, values)):
            out["actuelle"][0].append((st[0], st[1], st[2], adv))
    choices = [(s, i) for s in learners for i, st in enumerate(steps[s]) if int(st[1].sum()) > 1]  # une seule annonce : gradient nul
    if not choices:
        return {m: ([], shared) if m != "actuelle" else out[m] for m in METHODS}, base, game
    seat, at = rng.choice(choices)
    obs, mask, first, logp, _ = steps[seat][at]
    probs = logp.exp()
    known = {first: (pts[seat], 0.0)}

    def result(action):
        if action not in known:
            t = time.perf_counter()
            b = auction({s: Seat(net, s, draw, at if s == seat else None, action) for s in ai}, hands, dealer, trou)
            p = pts[seat] if same_auction(b, base) else points(b, hands, dealer)[0][seat]
            known[action] = p, time.perf_counter() - t
        return known[action][0]

    def cost(actions):
        return shared + sum(known[a][1] for a in set(actions))

    drawn = [first] + rng.choices(range(len(probs)), weights=probs.tolist(), k=3)
    w = drawn_weights([result(a) for a in drawn])
    out["tirees4"] = [(obs, mask, a, len(choices) * x) for a, x in zip(drawn, w)], cost(drawn)
    order = [a for a in probs.argsort(descending=True).tolist() if mask[a]]
    top, rest = order[:3], order[3:]
    mass = sum(float(probs[a]) for a in rest)
    other = None
    if rest and mass > 0:  # l'annonce jouee, si elle est parmi les autres, y est deja tiree selon ses probabilites
        other = first if first in rest else rng.choices(rest, weights=[float(probs[a]) for a in rest])[0]
    w, last = top_weights([float(probs[a]) for a in top], [result(a) for a in top], mass, None if other is None else result(other))
    out["top3+1"] = [(obs, mask, a, len(choices) * x) for a, x in zip(top + [other], w + [last]) if a is not None], cost(
        top + ([] if other is None else [other]))
    return out, base, game


def gradient(net, rows):
    """Somme des poids x grad log pi (tronc et tete d'annonce)."""
    params = [q for n, q in net.named_parameters() if not n.startswith("value")]
    if not rows:
        return torch.zeros(sum(q.numel() for q in params))
    obs, mask, action, weight = zip(*rows)
    logits, _ = net(torch.stack(obs))
    logp = torch.log_softmax(logits.masked_fill(~torch.stack(mask), NEG_INF), 1)
    picked = logp[torch.arange(len(rows)), torch.tensor(action)]
    return torch.cat([g.flatten() for g in torch.autograd.grad((picked * torch.tensor(weight, dtype=torch.float32)).sum(), params)])


def chunk(args):
    state, seed, seconds = args
    net, rng = load(state), random.Random(seed)
    grads, clock = {m: [] for m in METHODS}, {m: 0.0 for m in METHODS}
    source = deals(rng)
    item, end = next(source), time.time() + seconds
    while time.time() < end:
        rows = {m: [] for m in METHODS}
        for _ in range(BATCH_DEALS):
            with torch.no_grad():
                out, b, game = one_deal(net, item, rng)
            for m in METHODS:
                rows[m] += out[m][0]
                clock[m] += out[m][1]
            item = source.send(next_pack(b, game, item[1]))
        for m in METHODS:
            grads[m].append(gradient(net, rows[m]) / BATCH_DEALS)
    return {m: torch.stack(g) for m, g in grads.items()}, clock


def variance(g):
    """Variance d'une donne (somme sur les poids), estimee lot par lot ; la moyenne est sans biais."""
    v = ((g - g.mean(0)) ** 2).sum(1) * BATCH_DEALS * len(g) / (len(g) - 1)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state")
    p.add_argument("--minutes", type=float, default=20)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    load_game_ai(a.weights)
    ck = torch.load(a.state, map_location="cpu") if a.state else {"net": warm_net().state_dict(), "deals": 0}
    args = [(ck["net"], 620_000_000 + a.seed * 1000 + i, 60 * a.minutes) for i in range(a.workers)]
    if a.workers == 1:
        parts = [chunk(args[0])]
    else:
        torch.multiprocessing.set_sharing_strategy("file_system")
        with mp.get_context("fork").Pool(a.workers) as pool:
            parts = pool.map(chunk, args)
    grads = {m: torch.cat([q[0][m] for q in parts]).double() for m in METHODS}
    batches = len(grads["actuelle"])
    deals_n = batches * BATCH_DEALS
    print("=== VARIANCE graine %d : reseau de %d donnes ; %d donnes, %d lots ===" % (a.seed, ck["deals"], deals_n, batches))
    seconds = {m: sum(q[1][m] for q in parts) / deals_n for m in METHODS}
    v = {m: variance(grads[m]) for m in METHODS}
    ref = v["actuelle"].mean() * seconds["actuelle"]
    for m in METHODS:
        # erreur type du rapport des moyennes, lots apparies
        ratio = float(v["actuelle"].mean() / v[m].mean())
        spread = (v["actuelle"] - ratio * v[m]).std() / v[m].mean() / math.sqrt(batches)
        speed = seconds["actuelle"] / seconds[m]
        print("%-9s variance par donne %.4g ; %.2f ms par donne ; variance %.2f +-%.2f fois plus faible ; variance x temps %.2f "
              "+-%.2f fois plus faible" % (m, v[m].mean(), 1000 * seconds[m], ratio, spread, float(ref / (v[m].mean() * seconds[m])),
                                          float(spread) * speed))
    # Gradients moyens : produit scalaire entre deux moities des lots, donc sans le bruit propre a chaque moyenne.
    half = [slice(0, None, 2), slice(1, None, 2)]
    dot = {(m, n): float(sum((grads[m][half[i]].mean(0) * grads[n][half[1 - i]].mean(0)).sum() for i in (0, 1)) / 2)
           for m in METHODS for n in METHODS}
    for m, n in itertools.combinations(METHODS, 2):
        norm = dot[m, m] * dot[n, n]
        print("direction moyenne %s / %s : %s" % (m, n, "cosinus %.2f" % (dot[m, n] / math.sqrt(norm))
                                                  if dot[m, m] > 0 and dot[n, n] > 0 else "noyee dans le bruit"))
    print("VARIANCE_DONE")


def test():
    # Sans biais : l'esperance du poids de chaque annonce vaut pi(a) x (points(a) - reference), seule la reference change.
    pi, pts = [0.5, 0.25, 0.15, 0.07, 0.03], [3.0, -8.0, 1.0, 20.0, -30.0]
    mean = sum(p * r for p, r in zip(pi, pts))
    want = [p * (r - mean) for p, r in zip(pi, pts)]
    got = [0.0] * 5
    for drawn in itertools.product(range(5), repeat=4):
        for a, w in zip(drawn, drawn_weights([pts[a] for a in drawn])):
            got[a] += math.prod(pi[x] for x in drawn) * w
    assert all(abs(x - y) < 1e-9 for x, y in zip(got, want)), (got, want)
    got = [0.0] * 5
    for other in (3, 4):
        w, last = top_weights(pi[:3], pts[:3], 0.1, pts[other])
        got = [g + pi[other] / 0.1 * x for g, x in zip(got, w + [last if other == a else 0.0 for a in (3, 4)])]
    shift = [(g - p * r) / p for g, p, r in zip(got, pi, pts)]
    assert max(shift) - min(shift) < 1e-9, shift


if __name__ == "__main__":
    test()
    main()
