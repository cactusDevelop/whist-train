"""Mesure hors ligne (cloud), essai 1 : quelles entrees et quelle taille de reseau predisent le mieux les points d'une donne ?
Criteres ecrits avant lancement : docs/mesures/entrees-taille-20261227.md.

1. Donnes jouees par un reseau deja entraine, aux memes tables qu'a l'entrainement ; une ligne par decision d'enchere.
2. Memes lignes pour 9 reseaux : 3 tailles x 3 entrees (actuelles ; tout en siege relatif ; + ordre des annonces).
3. Part des points expliquee sur des donnes jamais vues ; ecarts et erreurs types par donne.

Usage : python -u scripts/offline_inputs.py --state free_bid.pt --minutes 60 --seed 1   (sans --state : depart chaud, essai)
"""

import argparse
import math
import multiprocessing as mp
import random
import sys
import time

sys.path.insert(0, ".")

import numpy as np
import torch
import torch.nn as nn

from agents import expert_bot
from agents.bid_ppo import RETURN_SCALE
from agents.bid_route import bid_label
from engine import bidding
from engine.bid_summary import MAX_RANK
from engine.bidding import LADDER, MISERE_ORDER, NUM_BID_ACTIONS, bid_action_to_dict
from engine.cards import NUM_PLAYERS
from scripts.expert_bid_ab import load_game_ai
from scripts.raise_on_top_ab import points
from scripts.train_free_bid import EXTRA_DIM, SEAT_DIM, auction, deals, load, next_pack, pick_table, warm_net

HISTORY = 16  # annonces gardees, la plus recente d'abord
BLOCK = 200  # donnes de suite dans la meme part (apprentissage, reglage, test) : elles partagent le paquet
BATCH, EPOCHS, LR = 2048, 5, 1e-3
SEAT_AT, ROTATED = 52, (56, 60, 99)  # siege ; donneur, actifs, deja agi : 4 cases en siege absolu
KINDS = ("wait", "pass", "pass_parole", "raise", "propose", "emballer", "solo", "abondance", "solo_chelem", "misere", "keep")
SIZES = ("2x256", "2x512", "3x512r")
INPUTS = ("actuelles", "relatives", "relatives+ordre")

# Nombres a virgule de l'observation, ranges en entiers : nombre de camps / 4, rang le plus haut / 19.
UNIT = np.ones(bidding.OBS_DIM + EXTRA_DIM, dtype=np.float32)
UNIT[bidding.OBS_DIM - 2] = NUM_PLAYERS
for _rel in range(NUM_PLAYERS):
    UNIT[bidding.OBS_DIM + _rel * SEAT_DIM + 8 + len(LADDER) + 8] = MAX_RANK


def announcements():
    """{libelle: code} et les 16 nombres de chaque code : genre, couleur, force."""
    choices = [a for a in range(NUM_BID_ACTIONS) if bid_action_to_dict(a)["action"] != "trou_choice"]
    choices += [expert_bot.KEEP_TROU] + [(expert_bot.RAISE_KIND, k) for k in MISERE_ORDER]
    choices += [(expert_bot.RAISE_TO, level) for level in range(8, 14)]
    codes, rows = {}, []
    for c in choices:
        label = bid_label(c)
        if label in codes:
            continue
        info = bid_action_to_dict(c) if not isinstance(c, tuple) else {"action": "keep"} if c == expert_bot.KEEP_TROU else {
            "action": "misere", "kind": c[1]} if c[0] == expert_bot.RAISE_KIND else {"action": "raise", "level": c[1]}
        row = [float(info["action"] == k) for k in KINDS] + [float(info.get("suit") == s) for s in range(4)]
        row.append(LADDER["misere-" + info["kind"]] / MAX_RANK if "kind" in info else info.get("level", 0) / 13)
        codes[label] = len(rows)
        rows.append(row)
    return codes, rows


CODES, CODE_ROWS = announcements()


def history_table():
    """Ligne 0 = pas d'annonce ; 1 + siege relatif * codes + code = siege relatif (4) puis annonce."""
    rows = [[0.0] * (4 + len(CODE_ROWS[0]))]
    for rel in range(NUM_PLAYERS):
        rows += [[float(rel == r) for r in range(NUM_PLAYERS)] + row for row in CODE_ROWS]
    return torch.tensor(rows)


def history(said, seat):
    """said : [(siege, code)] avant la decision."""
    out = [1 + (s - seat) % NUM_PLAYERS * len(CODE_ROWS) + c for s, c in reversed(said[-HISTORY:])]
    return out + [0] * (HISTORY - len(out))


def collect(args):
    state, seed, seconds = args
    net, rng = load(state), random.Random(seed)
    torch.manual_seed(seed)
    rows, n = {"x": [], "h": [], "y": [], "deal": []}, 0
    source = deals(rng)
    item, end = next(source), time.time() + seconds
    while time.time() < end:
        hands, dealer, trou = item
        ai, learners = pick_table(rng, net, None)
        steps, trace = {s: [] for s in learners}, []
        b = auction(ai, hands, dealer, trou, steps, trace=trace)
        pts, game = points(b, hands, dealer)
        said, turn = [], {s: 0 for s in learners}
        for s, choice, _ in trace:
            if s in turn:  # la i-eme annonce du siege est sa i-eme decision
                rows["x"].append(np.rint(steps[s][turn[s]][0].numpy() * UNIT).astype(np.uint8))
                rows["h"].append(history(said, s))
                rows["y"].append(pts[s])
                rows["deal"].append(n)
                turn[s] += 1
            said.append((s, CODES[bid_label(choice)]))
        assert all(turn[s] == len(steps[s]) for s in learners)
        n += 1
        item = source.send(next_pack(b, game, dealer))
    return n, np.stack(rows["x"]), np.array(rows["h"], dtype=np.int16), np.array(rows["y"], dtype=np.float32), np.array(rows["deal"])


def relative(x):
    """Tout en siege relatif : le siege absolu disparait, les blocs absolus tournent."""
    x = x.clone()
    seat = x[:, SEAT_AT:SEAT_AT + 4].argmax(1, keepdim=True)
    at = (seat + torch.arange(4)) % 4
    for start in ROTATED:
        x[:, start:start + 4] = x[:, start:start + 4].gather(1, at)
    x[:, SEAT_AT:SEAT_AT + 4] = 0
    return x


class Predictor(nn.Module):
    def __init__(self, inputs, size):
        super().__init__()
        layers, width = int(size[0]), int(size[2:5])
        self.residual = size.endswith("r")
        self.layers = nn.ModuleList([nn.Linear(inputs if i == 0 else width, width) for i in range(layers)])
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            z = torch.tanh(layer(x))
            x = x + z if self.residual and i else z
        return self.out(x).squeeze(-1)


def fit(data, inputs, size, parts, seed):
    """-> carres des erreurs sur les lignes de test, au passage le meilleur sur la part de reglage."""
    x, h, y = data["x" if inputs == "actuelles" else "rel"], data["h"], data["y"]
    table, unit, ordered = history_table(), 1 / torch.from_numpy(UNIT), inputs.endswith("ordre")

    def batch(idx):
        f = x[idx].float() * unit
        return torch.cat([f, table[h[idx].long()].flatten(1)], 1) if ordered else f

    def errors(idx):
        with torch.no_grad():
            return torch.cat([(net(batch(i)) * RETURN_SCALE - y[i]) ** 2 for i in idx.split(16384)])

    torch.manual_seed(seed)
    net = Predictor(x.shape[1] + (table.shape[1] * HISTORY if ordered else 0), size)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    train, tune, test_rows = parts
    total, step, best = EPOCHS * math.ceil(len(train) / BATCH), 0, None
    for _ in range(EPOCHS):
        for idx in train[torch.randperm(len(train))].split(BATCH):
            for g in opt.param_groups:
                g["lr"] = LR * (1 + math.cos(math.pi * step / total)) / 2
            loss = ((net(batch(idx)) - y[idx] / RETURN_SCALE) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
        score = float(errors(tune).mean())
        if best is None or score < best[0]:
            best = score, errors(test_rows)
    return best[1].double()


def gain(base, new, spread, deal):
    """Hausse de la part expliquee (en points de %) et erreur type par donne."""
    diff = (base - new) / spread * 100
    sums = torch.zeros(int(deal.max()) + 1, dtype=torch.double).index_add_(0, deal, diff - diff.mean())
    return float(diff.mean()), float(sums.pow(2).sum().sqrt() / len(diff))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state")
    p.add_argument("--minutes", type=float, default=60, help="duree de la collecte ; l'ajustement s'ajoute")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    load_game_ai(a.weights)
    ck = torch.load(a.state, map_location="cpu") if a.state else {"net": warm_net().state_dict(), "deals": 0}
    args = [(ck["net"], 610_000_000 + a.seed * 1000 + i, 60 * a.minutes) for i in range(a.workers)]
    if a.workers == 1:
        parts = [collect(args[0])]
    else:
        with mp.get_context("fork").Pool(a.workers) as pool:
            parts = pool.map(collect, args)
    torch.set_num_threads(a.workers)
    offset = np.cumsum([0] + [q[0] for q in parts])
    block = torch.from_numpy(np.concatenate([q[4] // BLOCK * a.workers + i for i, q in enumerate(parts)]))
    deal = torch.from_numpy(np.concatenate([q[4] + offset[i] for i, q in enumerate(parts)]))
    data = {k: torch.from_numpy(np.concatenate([q[j] for q in parts])) for j, k in ((1, "x"), (2, "h"), (3, "y"))}
    del parts
    data["rel"] = relative(data["x"])
    fold = block // a.workers % 10
    split = [(fold < 8).nonzero().flatten(), (fold == 8).nonzero().flatten(), (fold == 9).nonzero().flatten()]
    y, d = data["y"][split[2]].double(), deal[split[2]]
    spread = ((y - y.mean()) ** 2).mean()
    print("=== ENTREES ET TAILLE graine %d : reseau de %d donnes ; %d donnes, decisions %s (apprentissage, reglage, test) ===" % (
        a.seed, ck["deals"], offset[-1], [len(s) for s in split]))
    print("ecart type des points %.2f ; plus de %d annonces avant la decision : %.2f %%" % (
        math.sqrt(spread), HISTORY - 1, 100 * float((data["h"][:, -1] != 0).float().mean())), flush=True)
    errors = {}
    for size in SIZES:
        for inputs in INPUTS:
            t = time.time()
            e = errors[size, inputs] = fit(data, inputs, size, split, a.seed)
            line = "%-7s %-16s part expliquee %6.2f %%" % (size, inputs, 100 * float(1 - e.mean() / spread))
            for name, ref in (("2x256 actuelles", ("2x256", "actuelles")), ("meme taille, actuelles", (size, "actuelles")),
                              ("meme taille, relatives", (size, "relatives"))):
                if ref in errors and ref != (size, inputs):
                    line += " ; contre %s %+.2f +-%.2f" % ((name,) + gain(errors[ref], e, spread, d))
            print(line + " (%.0f s)" % (time.time() - t), flush=True)
    print("ENTREES_DONE")


def test():
    assert bidding.OBS_DIM == 105 and len(UNIT) == bidding.OBS_DIM + EXTRA_DIM
    # Tourner la table de k sieges ne change rien aux entrees relatives, mais change les actuelles.
    b, hand = bidding.Bidding(1), list(range(0, 52, 4))
    b.apply(2, bidding.ACTION_WAIT)
    b2 = bidding.Bidding(3)
    b2.apply(0, bidding.ACTION_WAIT)
    x, x2 = (torch.tensor([np.rint(np.array(bidding.observation(q, s, hand)) * UNIT[:105]).tolist()]) for q, s in ((b, 3), (b2, 1)))
    assert not torch.equal(x, x2) and torch.equal(relative(x), relative(x2))
    got = history_table()[history([(2, CODES["wait"]), (3, CODES["pass"])], 3)]
    assert got[0, 0] == 1 and got[0, 4 + KINDS.index("pass")] == 1 and got[1, 3] == 1 and got[1, 4] == 1 and got[2:].sum() == 0
    base, deal = torch.tensor([4.0, 4.0, 2.0, 2.0]).double(), torch.tensor([0, 0, 1, 1])
    assert gain(base, base - 1, 10.0, deal) == (10.0, 0.0)


if __name__ == "__main__":
    test()
    main()
