"""Maudits et Brimborion : match entier avec / sans le joker dans le deck du joueur (memes graines), points du
joueur sur 5 donnes ; contre un boss, aussi la victoire selon sa vraie regle (RogueBosses need / max_hands).
Cloud uniquement. Criteres : docs/mesures/lot3-d6eb-20261227.md, docs/mesures/fantome-5beb-20261227.md.

Usage : python scripts/curse_ab.py --minutes 80 --workers 4 --seed 190000000 --ids joueur_fantome2
Sorties : <out>.json, <out>.md (mis a jour a chaque lot).
"""

import argparse
import json
import math
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, ".")

from engine import joker_match as jm
from engine import jokers as J

IDS = ("pacte_du_tenancier", "joueur_fantome2", "joueur_fantome", "cartes_marquees", "brimborion_dore2")
BOSS_HANDS = {"moine": 6, "baronne": 4, "fossoyeur": 5, "grand_maitre": 5}  # rogue_bosses.gd max_hands
BOSS_NEED = 2  # rogue_bosses.gd need, le meme pour les quatre
BATCH = 80
MIN_GROUP = 200  # premiers jokers trop rares : pas de ligne


def total(cfg, seed, policy):
    """-> (points du joueur, premier joker paye de la 1re donne)."""
    m, pts, first = jm.Match(cfg, seed), 0, ""
    for i in range(jm.HANDS_PER_MATCH):
        h = m.next_hand()
        pts += jm.play_out(h, policy)[jm.PLAYER]
        if i == 0:
            first = J.base_id(m.state.first_cast[jm.PLAYER]) or "aucun"
        m.finish(h)
    return pts, first


def boss_won(cfg, seed, policy):
    """WinConditions.BossFalls : le contrat du boss chute BOSS_NEED fois en max_hands donnes."""
    left, falls = BOSS_HANDS[cfg["boss"]], 0
    m = jm.Match(dict(cfg, max_hands=left), seed)
    while falls < BOSS_NEED and BOSS_NEED - falls <= left:
        h = m.next_hand()
        pts = jm.play_out(h, policy)
        who = h.contract.get("declarer", (h.contract.get("declarers") or [-1])[0])
        falls += pts[who] - h.rules.score_bonus[who] < 0  # l'ecart du contrat, sans les points ajoutes en jeu
        left -= 1
        m.finish(h)
    return int(falls >= BOSS_NEED)


def worker(args):
    seeds, weights, ids = args
    from scripts.train_jokers import make_policy
    policy, rows = make_policy(weights), []
    for seed in seeds:
        rng = random.Random(seed)
        cfg = jm.random_config(rng)
        deck = [j for j in cfg["deck"] if not J.acts_from_deck(j)]
        cfg.update(style="expert", deck=deck)
        mseed = rng.randrange(1 << 30)
        cfgs = [cfg] + [dict(cfg, deck=deck + [j]) for j in ids]
        pts = [total(c, mseed, policy) for c in cfgs]
        wins = [boss_won(c, mseed, policy) for c in cfgs] if cfg["kind"] == "boss" else None
        rows.append((cfg.get("boss") or "elite_acte%d" % cfg["act"], pts[0][1], [p - pts[0][0] for p, _f in pts[1:]], wins))
    return rows


def stat(xs):
    n = len(xs)
    m = sum(xs) / n
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, n - 1) / n)


def verdict(m, se):
    return "aide" if m - 2.58 * se > 0 else "nuit" if m + 2.58 * se < 0 else "indecis"


def render(rows, ids, out_prefix):
    out = {"spec_hash": J.JOKER_SPEC_HASH, "matches": len(rows), "jokers": {}, "victoires_boss": {}, "premier_joker": {}}
    lines = ["# Maudits, avec / sans (%s, %d matchs)" % (J.JOKER_SPEC_HASH, len(rows)), "",
             "| joker | adversaire | n | points par match | se | verdict |", "|---|---|---|---|---|---|"]

    def row(jid, group, xs, table):
        m, se = stat(xs)
        table.setdefault(jid, {})[group] = {"n": len(xs), "mean": round(m, 3), "se": round(se, 3), "verdict": verdict(m, se)}
        return "| %s | %s | %d | %+.2f | %.2f | %s |" % (jid, group, len(xs), m, se, verdict(m, se))

    for i, jid in enumerate(ids):
        for who in ["tous"] + sorted({r[0] for r in rows}):
            lines.append(row(jid, who, [r[2][i] for r in rows if who in ("tous", r[0])], out["jokers"]))
    lines += ["", "## Victoires contre les boss, vraie regle (points de %)", "",
              "| joker | boss | n | sans | avec | ecart | se | verdict |", "|---|---|---|---|---|---|---|---|"]
    for i, jid in enumerate(ids):
        for boss in sorted(BOSS_HANDS):
            w = [r[3] for r in rows if r[0] == boss]
            if not w:
                continue
            m, se = stat([100 * (x[i + 1] - x[0]) for x in w])
            base, with_ = (100 * sum(x[k] for x in w) / len(w) for k in (0, i + 1))
            out["victoires_boss"].setdefault(jid, {})[boss] = {"n": len(w), "sans": round(base, 2), "avec": round(with_, 2),
                                                               "ecart": round(m, 3), "se": round(se, 3), "verdict": verdict(m, se)}
            lines.append("| %s | %s | %d | %.1f | %.1f | %+.2f | %.2f | %s |" % (jid, boss, len(w), base, with_, m, se, verdict(m, se)))
    lines += ["", "## Selon le premier joker joue a la 1re donne, sans le maudit", "",
              "| joker | premier joue | n | points par match | se | verdict |", "|---|---|---|---|---|---|"]
    groups = {}
    for r in rows:
        groups.setdefault(r[1], []).append(r[2])
    for i, jid in enumerate(ids):
        big = {f: [d[i] for d in ds] for f, ds in groups.items() if len(ds) >= MIN_GROUP}
        for f in sorted(big, key=lambda f: -stat(big[f])[0]):
            lines.append(row(jid, f, big[f], out["premier_joker"]))
    with open(out_prefix + ".json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(out_prefix + ".md", "w", encoding="utf-8") as f:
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
    ap.add_argument("--ids", default=",".join(IDS))
    ap.add_argument("--out", default="curse_ab")
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    args = ap.parse_args()
    ids = args.ids.split(",")
    unknown = [j for j in ids if not J.known(j)]
    if unknown:
        raise SystemExit("jokers inconnus : %s" % unknown)
    net = PolicyValueNet(O.OBS_DIM, J.ACTION_DIM)
    net.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["net"])
    w, rows, end = net_to_numpy(net), [], time.time() + args.minutes * 60
    with Pool(args.workers) as pool:
        while True:
            seeds = range(args.seed + len(rows), args.seed + len(rows) + BATCH)
            for part in pool.map(worker, [(seeds[i::args.workers], w, ids) for i in range(args.workers)]):
                rows.extend(part)
            lines = render(rows, ids, args.out)
            print("matchs %d, %.0f min restantes" % (len(rows), (end - time.time()) / 60), flush=True)
            if time.time() >= end:
                break
    print("\n".join(lines))


if __name__ == "__main__":
    main()
