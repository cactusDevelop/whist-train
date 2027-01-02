"""Pilote : l'IA d'enchere libre peut-elle apprendre ce que la simulation a trouve (mesure 3) ? Conseil :
docs/conseils/council-methode-enchere-libre-20261228.md. Criteres ecrits avant lancement : docs/mesures/pilote-recherche-20261228.md.

1. Rejoue les donnes de scripts/bid_margin.py sans simulation pour retrouver ce que l'IA voyait ; l'annonce tiree et sa probabilite doivent
   ressortir a l'identique (un bloc different est ecarte, plus de 1 % de blocs differents = arret).
2. Une copie du reseau apprend ; reglage choisi par validation croisee (chaque run est note par des reseaux qui ne l'ont pas appris).
   nettes : copie les corrections nettes (c = 1.5), garde l'annonce d'origine ailleurs. notes : suit toutes les notes, retenu par
   l'ecart a l'origine (KL), pour moyenner le bruit d'une decision a l'autre.
3. La copie apprise sur les 6 runs joue des donnes neuves contre le reseau d'origine, memes donnes et memes tirages.

--tour N : iterations suivantes (la copie devient le reseau de depart, notee par une nouvelle simulation) : « notes » seulement, plus fort
et plus long, donnes neuves propres a chaque tour. Affiche VERDICT : REUSSI / NON TRANCHE / ECHOUE.
--calibrate : essaie aussi « etalon », les notes corrigees vers le gain reel (calibrated), apprises sur les seuls runs d'apprentissage.
--current-bots : bots actuels du jeu (docs/mesures/tour8-20261231.md).
--versus RESEAU : la copie apprise est jugee contre ce reseau, et non contre celui dont elle part (docs/conseils/council-apres-tour-4-20261230.md).

Usage : python -u scripts/search_pilot.py --state free_bid.pt --raw marge_bots_1.jsonl.gz ... --out pilote.pt
"""

import argparse
import collections
import copy
import gzip
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time

sys.path.insert(0, ".")

import numpy as np
import torch

from agents.checkpoint_io import safe_save
from engine.bidding import NUM_BID_ACTIONS, Bidding
from scripts import bid_margin as m
from scripts import train_free_bid
from scripts.expert_bid_ab import load_game_ai
from scripts.free_bid_table import clustered, line
from scripts.raise_on_top_ab import points
from scripts.train_free_bid import LR, MINIBATCH, auction, deals, full_observation, legal_mask, load, next_pack, same_auction

C = 1.5  # seuil retenu par la mesure 3
EPOCHS = (2, 5, 10)
SETTINGS = [("nettes", x) for x in (0.3, 1.0, 3.0)] + [("notes", x) for x in (3.0, 10.0, 30.0)]  # poids des corrections ; points par unite de KL
NEXT_EPOCHS, NEXT_SETTINGS = (20, 40, 80), [("notes", x) for x in (0.1, 0.25, 0.5)]  # au-dela du bord choisi aux tours 2 a 4 (0.5, 20)
CAL_EPOCHS, CAL_SETTINGS = (5, 10, 20, 40), [("notes", 0.25)] + [("etalon", x) for x in (0.05, 0.1, 0.25, 0.5)]
FOLDS = 5
SE_BINS = (1.0, 2.0, 3.0, 4.0, 6.0)
RIDGE = (900.0, 2500.0)  # biais, pentes : bruit d'une donne (15 points) au carre / ecart plausible (0.5 point, 0.3) au carre
GOAL = 0.05
FRESH_SEED = 1_990_000_000
FRESH_BLOCK = 200
STATE = {}  # herite par fork


def replay_block(args):
    """-> decisions du bloc avec leurs notes, ou None si le rejeu differe des lignes brutes."""
    seed, table, rows = args
    rng, out = random.Random(seed), []
    source, net = deals(rng), STATE["net"]
    item = next(source)
    for k, row in enumerate(rows):
        hands, dealer, trou = item
        seat, draw = rng.randrange(4), rng.randrange(2 ** 31)
        nets = {s: net for s in range(4) if s == seat or table == "IA"}
        torch.manual_seed(draw)
        if row["trou"] != (trou is not None):
            return None
        if trou is not None:
            b = auction(nets, hands, dealer, trou)
        else:
            log = []
            b = m.finish(Bidding(dealer), hands, nets, log)
            steps = iter(row["etapes"])
            for before, who, _, action, probs in log:
                if who != seat or int((probs > 0).sum()) < 2:
                    continue
                step = next(steps, None)
                if step is None or step["tiree"] != action or abs(step["p"] - float(probs[action])) > 1e-3:
                    return None
                out.append((k, np.array(full_observation(before, seat, hands[seat]), dtype=np.float32), legal_mask(before, seat, hands[seat]).numpy(), step))
            if next(steps, None) is not None:
                return None
        item = source.send(next_pack(b, points(b, hands, dealer, seat)[1], dealer))
    return seed, out


def tensors(blocks, net):
    """blocks : [(run, bloc, decisions)] -> tableaux, une ligne par decision, dans l'ordre des donnes."""
    flat = [(run, seed, k, obs, mask, step) for run, seed, rows in blocks for k, obs, mask, step in rows]
    n = len(flat)
    d = {"run": [x[0] for x in flat], "deal": [(x[1], x[2]) for x in flat],
         "obs": torch.from_numpy(np.stack([x[3] for x in flat])), "mask": torch.from_numpy(np.stack([x[4] for x in flat])),
         "action": torch.tensor([x[5]["tiree"] for x in flat]), "target": torch.full((n,), -1)}
    d["note"], d["se"], d["real"] = (torch.zeros(n, NUM_BID_ACTIONS) for _ in range(3))
    d["noted"] = torch.zeros(n, NUM_BID_ACTIONS, dtype=torch.bool)
    pick = m.search_rule(C)
    for i, x in enumerate(flat):
        for a, _, note, se, real in x[5]["notees"]:
            d["note"][i, a], d["se"][i, a], d["real"][i, a], d["noted"][i, a] = note, se, real, True
        best = pick(x[5])
        if best is not None:
            d["target"][i] = best[0]
    d["logp"] = log_policy(net, d["obs"], d["mask"])
    return d


def calibrated(table, action, note, se, real, fit):
    """Gain reel attendu de chaque note, selon l'annonce et l'erreur type de la note. Une ligne par note ; appris sur les lignes `fit` seulement,
    table par table : gain ~ biais de l'annonce + pente x note (pente de la table + ecart de l'annonce + ecart de la tranche d'erreur type)."""
    out, n = torch.zeros(len(note), dtype=torch.float64), NUM_BID_ACTIONS
    note, real, bins = note.double(), real.double(), torch.bucketize(se, torch.tensor(SE_BINS))
    size = 2 * n + len(SE_BINS) + 1
    for t in table.unique().tolist():
        mine = (table == t) & (se > 0)
        use = mine & fit
        slope = (note[use] * real[use]).sum() / (note[use] ** 2).sum().clamp(min=1e-9)
        cols = torch.stack([action, n + action, 2 * n + bins], 1)
        vals = torch.stack([torch.ones_like(note), note, note], 1)
        xx, xy = torch.zeros(size * size, dtype=torch.float64), torch.zeros(size, dtype=torch.float64)
        for i in range(3):
            xy.index_add_(0, cols[use, i], vals[use, i] * (real[use] - slope * note[use]))
            for j in range(3):
                xx.index_add_(0, cols[use, i] * size + cols[use, j], vals[use, i] * vals[use, j])
        ridge = torch.full((size,), RIDGE[1], dtype=torch.float64)
        ridge[:n] = RIDGE[0]
        w = torch.linalg.solve(xx.view(size, size) + torch.diag(ridge), xy)
        out[mine] = slope * note[mine] + (w[cols[mine]] * vals[mine]).sum(1)
    return out.float()


def corrected(d, rows):
    """d["note"] corrigee, apprise sur ces lignes seulement."""
    i, a = d["noted"].nonzero(as_tuple=True)
    table, fit = torch.tensor([r[0] == "bots" for r in d["run"]]).long(), torch.zeros(len(d["run"]), dtype=torch.bool)
    fit[rows] = True
    note = d["note"].clone()
    note[i, a] = calibrated(table[i], a, d["note"][i, a], d["se"][i, a], d["real"][i, a], fit[i])
    return note


def log_policy(net, obs, mask):
    return torch.log_softmax(net(obs)[0].masked_fill(~mask, -1e9), 1)


def loss_of(net, d, idx, mode, strength):
    logp, old = log_policy(net, d["obs"][idx], d["mask"][idx]), d["logp"][idx]
    kl = (old.exp() * (old - logp)).sum(1)
    if mode != "nettes":
        return (strength * kl - (logp.exp() * d["note"][idx]).sum(1)).mean() / strength
    target = d["target"][idx]
    fix = target >= 0
    copied = -logp.gather(1, target.clamp(min=0).unsqueeze(1)).squeeze(1)
    return torch.where(fix, strength * copied, kl).mean()


def learn(d, rows, mode, strength, epochs, seed):
    """Copie du reseau d'origine -> [(nombre de passages, reseau)]."""
    torch.manual_seed(seed)
    if mode == "etalon":
        d = {**d, "note": corrected(d, rows)}
    out = []
    with torch.enable_grad():
        net = copy.deepcopy(STATE["net"]).train().requires_grad_(True)
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        for e in range(1, max(epochs) + 1):
            for idx in rows[torch.randperm(len(rows))].split(MINIBATCH):
                opt.zero_grad()
                loss_of(net, d, idx, mode, strength).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
            if e in epochs:
                out.append((e, copy.deepcopy(net).eval()))
    return out


def one_change(d, rows, new):
    """Gain reel attendu si le nouveau reseau change une seule annonce par donne (la premiere), comme la mesure 3 : il garde l'annonce tiree
    avec probabilite min(1, nouveau / ancien), sinon passe a une annonce qu'il renforce. -> ({donne: gain}, part changee, part sans note)"""
    old, new = d["logp"][rows].exp().double(), new.exp().double()
    a = d["action"][rows].unsqueeze(1)
    stay = (new.gather(1, a) / old.gather(1, a)).clamp(max=1.0)
    up = (new - old).clamp(min=0).scatter(1, a, 0.0)
    move = (1 - stay) * up / up.sum(1, keepdim=True).clamp(min=1e-12)
    gain = (move * d["real"][rows]).sum(1).tolist()
    blind = (move * ~d["noted"][rows]).sum(1).tolist()
    value, still, changed, unseen = collections.defaultdict(float), {}, 0.0, 0.0
    for i, g, x, s in zip(rows.tolist(), gain, blind, stay.squeeze(1).tolist()):
        k = d["deal"][i]
        p = still.get(k, 1.0)
        value[k] += p * g
        changed += p * (1 - s)
        unseen += p * x
        still[k] = p * s
    return value, changed, unseen


def fold(args):
    """Apprend sans les runs tenus a part, note dessus."""
    held, mode, strength = args
    d = STATE["data"]
    out_of = torch.tensor([r in held for r in d["run"]])
    test = out_of.nonzero().flatten()
    out = []
    for e, net in learn(d, (~out_of).nonzero().flatten(), mode, strength, STATE["epochs"], 1):
        value, changed, unseen = one_change(d, test, log_policy(net, d["obs"][test], d["mask"][test]))
        out.append(((mode, strength, e), held, dict(value), changed, unseen))
    return out


def fresh_block(seed):
    """Donnes neuves : copie contre original au meme siege, contre 3 bots ou 3 originaux. -> [(table, bloc, ecart, encheres differentes)]"""
    rng, rows = random.Random(seed), []
    source, net, new = deals(rng), STATE["net"], STATE["new"]
    item = next(source)
    for _ in range(FRESH_BLOCK):
        hands, dealer, trou = item
        seat, draw = rng.randrange(4), rng.randrange(2 ** 31)
        for table in ("IA", "bots"):  # bots en dernier : son paquet sert a la donne suivante
            nets = {s: net for s in range(4) if s == seat or table == "IA"}
            torch.manual_seed(draw)
            ref = auction(nets, hands, dealer, trou)
            torch.manual_seed(draw)
            alt = auction({**nets, seat: new}, hands, dealer, trou)
            same = same_auction(ref, alt)
            if same and table == "IA":
                rows.append((table, seed, 0.0, False))
                continue
            pts, game = points(ref, hands, dealer, seat)
            rows.append((table, seed, 0.0 if same else points(alt, hands, dealer, seat)[0][seat] - pts[seat], not same))
        item = source.send(next_pack(ref, game, dealer))
    return rows


def read_raw(path):
    table, graine = re.search(r"marge_(bots|IA)_(\d+)\.jsonl\.gz$", path).groups()
    by = collections.defaultdict(list)
    with gzip.open(path, "rt", encoding="utf8") as f:
        for x in f:
            r = json.loads(x)
            by[r["bloc"]].append(r)
    return (table, int(graine)), [(seed, table, rows) for seed, rows in by.items()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state", required=True)
    p.add_argument("--raw", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--minutes", type=float, default=50, help="plus aucune donne neuve commencee apres")
    p.add_argument("--tour", type=int, default=1)
    p.add_argument("--versus", help="reseau adverse du match sur donnes neuves (defaut : --state)")
    p.add_argument("--goal", type=float, default=GOAL, help="gain minimal contre 3 bots")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--current-bots", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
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
    STATE["net"] = load(torch.load(a.state, map_location="cpu")["net"])
    STATE["epochs"], settings = (EPOCHS, SETTINGS) if a.tour == 1 else (NEXT_EPOCHS, NEXT_SETTINGS)
    if a.calibrate:
        STATE["epochs"], settings = CAL_EPOCHS, CAL_SETTINGS
    ctx = mp.get_context("fork")

    blocks, bad, total, lengths = [], 0, 0, {}
    with ctx.Pool(a.workers) as pool:
        for path in a.raw:
            run, jobs = read_raw(path)
            for job, got in zip(jobs, pool.imap(replay_block, jobs)):
                total += 1
                bad += got is None
                if got is not None:
                    blocks.append((run, *got))
                    lengths[run, got[0]] = len(job[2])
            print("rejeu %s : %d blocs differents sur %d lus, %.0f s" % (run, bad, total, time.time() - start), flush=True)
    if bad > total / 100:
        raise SystemExit("ARRET : rejeu different sur %d blocs sur %d" % (bad, total))
    d = STATE["data"] = tensors(blocks, STATE["net"])
    print("%d decisions, %d corrections nettes" % (len(d["run"]), int((d["target"] >= 0).sum())), flush=True)

    def table_rows(value, table):
        return [(seed, value.get((seed, k), 0.0)) for (run, seed), n in lengths.items() if run[0] == table for k in range(n)]

    runs = sorted(set(d["run"]))
    groups = [[r] for r in runs] if a.tour == 1 else [g for g in (runs[i::FOLDS] for i in range(FOLDS)) if g]
    results = collections.defaultdict(lambda: [{}, 0.0, 0.0])
    with ctx.Pool(a.workers) as pool:
        for part in pool.imap(fold, [(g, *s) for s in settings for g in groups]):
            for setting, _, value, changed, unseen in part:
                acc = results[setting]
                acc[0].update(value)
                acc[1] += changed
                acc[2] += unseen
    print("=== VALIDATION CROISEE, %.0f s : une annonce changee par donne, gain reel, runs non appris ===" % (time.time() - start))
    for setting, (value, changed, unseen) in results.items():
        name = "%s %g, %d passages" % setting
        for table in ("bots", "IA"):
            line("%s, table %s" % (name, table), table_rows(value, table))
        print("      donnes changees %.1f %%, dont vers une annonce sans note %.1f %%" % (100 * changed / sum(lengths.values()), 100 * unseen / max(changed, 1e-9)))

    def score(setting):
        rows = table_rows(results[setting][0], "bots")
        return sum(v for _, v in rows) / len(rows)
    best = max(results, key=score)
    print("REGLAGE CHOISI : %s %g, %d passages" % best, flush=True)
    new = STATE["new"] = learn(d, torch.arange(len(d["run"])), best[0], best[1], (best[2],), 2)[0][1].requires_grad_(False)
    safe_save({"net": new.state_dict(), "reglage": best}, a.out)

    first = FRESH_SEED + (a.tour - 1) * 1_000_000
    if a.versus:
        STATE["net"] = load(torch.load(a.versus, map_location="cpu")["net"])
        first += 500_000  # donnes jamais jouees par le tour lui-meme
    rows, i = [], 0
    with ctx.Pool(a.workers) as pool:
        while not rows or time.time() - start < 60 * a.minutes:
            for part in pool.imap(fresh_block, [first + j for j in range(i, i + 4 * a.workers)]):
                rows += part
            i += 4 * a.workers
    print("=== PILOTE : copie contre original, donnes neuves, %.0f s ===" % (time.time() - start))
    for table in ("bots", "IA"):
        mine = [x for x in rows if x[0] == table]
        line("table %s, points par donne" % table, [(b, v) for _, b, v, _ in mine])
        print("      encheres differentes %.1f %%" % (100 * sum(x[3] for x in mine) / len(mine)))
    z = {}
    for table in ("bots", "IA"):
        n, mean, se = clustered([(None, b, v) for t, b, v, _ in rows if t == table])
        z[table] = mean, se
    (gain, se), (ia, ia_se) = z["bots"], z["IA"]
    print("VERDICT : " + ("ECHOUE" if gain + 1.645 * se < a.goal or ia < -2 * ia_se else
                          "REUSSI" if gain >= a.goal and gain > 2 * se else "NON TRANCHE"))
    print("SEARCH_PILOT_DONE")


if __name__ == "__main__":
    main()
