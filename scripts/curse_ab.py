"""Maudits et Brimborion : match entier avec / sans le joker dans le deck du joueur (memes graines), points du
joueur sur le match. Cloud uniquement. Critere : docs/mesures/lot3-d6eb-20261227.md.

Usage : python scripts/curse_ab.py --minutes 80 --workers 4 --seed 160000000
Sorties : curse_ab.json, curse_ab.md (mis a jour a chaque lot).
"""

import argparse
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, ".")

from engine import joker_match as jm
from engine import jokers as J

IDS = ("pacte_du_tenancier", "joueur_fantome2", "joueur_fantome", "cartes_marquees", "brimborion_dore2")
BATCH = 80


def total(cfg, seed, policy):
    m, pts = jm.Match(cfg, seed), 0
    for _ in range(jm.HANDS_PER_MATCH):
        h = m.next_hand()
        pts += jm.play_out(h, policy)[jm.PLAYER]
        m.finish(h)
    return pts


def worker(args):
    seeds, weights = args
    from scripts.train_jokers import make_policy
    policy, rows = make_policy(weights), []
    for seed in seeds:
        rng = random.Random(seed)
        cfg = jm.random_config(rng)
        deck = [j for j in cfg["deck"] if not J.acts_from_deck(j)]
        cfg.update(style="expert", deck=deck)
        mseed = rng.randrange(1 << 30)
        base = total(cfg, mseed, policy)
        rows.append((cfg.get("boss") or "elite_acte%d" % cfg["act"],
                     [total(dict(cfg, deck=deck + [j]), mseed, policy) - base for j in IDS]))
    return rows


def stat(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, n - 1) / n)


def verdict(m, se):
    return "aide" if m - 2.58 * se > 0 else "nuit" if m + 2.58 * se < 0 else "indecis"


def render(rows):
    out = {"spec_hash": J.JOKER_SPEC_HASH, "matches": len(rows), "jokers": {}}
    lines = ["# Maudits, avec / sans (%s, %d matchs)" % (J.JOKER_SPEC_HASH, len(rows)), "",
             "| joker | adversaire | n | points par match | se | verdict |", "|---|---|---|---|---|---|"]
    for i, jid in enumerate(IDS):
        for who in ["tous"] + sorted({w for w, _d in rows}):
            xs = [d[i] for w, d in rows if who in ("tous", w)]
            m, se = stat(xs)
            out["jokers"].setdefault(jid, {})[who] = {"n": len(xs), "mean": round(m, 3), "se": round(se, 3), "verdict": verdict(m, se)}
            lines.append("| %s | %s | %d | %+.2f | %.2f | %s |" % (jid, who, len(xs), m, se, verdict(m, se)))
    m, se = stat([d[1] - d[2] for _w, d in rows])
    out["fantome2_moins_fantome"] = {"mean": round(m, 3), "se": round(se, 3)}
    lines += ["", "Joueur Fantome recycle - ancien : %+.2f (se %.2f)" % (m, se)]
    with open("curse_ab.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open("curse_ab.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return lines


def main():
    import torch
    from agents.network import PolicyValueNet
    from engine import joker_obs as O
    from scripts.train_jokers import CHECKPOINT, net_to_numpy
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=80)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=160000000)
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    args = ap.parse_args()
    net = PolicyValueNet(O.OBS_DIM, J.ACTION_DIM)
    net.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["net"])
    w, rows, end = net_to_numpy(net), [], time.time() + args.minutes * 60
    with Pool(args.workers) as pool:
        while True:
            seeds = range(args.seed + len(rows), args.seed + len(rows) + BATCH)
            for part in pool.map(worker, [(seeds[i::args.workers], w) for i in range(args.workers)]):
                rows.extend(part)
            lines = render(rows)
            print("matchs %d, %.0f min restantes" % (len(rows), (end - time.time()) / 60), flush=True)
            if time.time() >= end:
                break
    print("\n".join(lines))


if __name__ == "__main__":
    main()
