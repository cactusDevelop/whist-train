"""IA D'ENCHERE LIBRE (demande utilisateur 27/12 : « entrainer des IAs libres pour qu'elles trouvent ce genre de
comportement d'elles-memes », a propos du bluff). PPO sur les vrais points de la donne, vraies regles ; ni imitation, ni
garde-fou, ni recompense de bluff. Le jeu de la carte reste celui du jeu (ai_insights.play).

L'annonce est TIREE selon les probabilites du reseau, a l'entrainement comme a la mesure (l'argmax ne peut pas melanger,
donc ni bluffer ni se mefier de facon imprevisible).
Entree : observation d'enchere + toutes les annonces publiques de chaque siege relatif (visible par le joueur).
Tables, un tiers chacune : 4 copies de l'IA (toutes apprennent) ; 1 ou 2 sieges IA contre une ancienne version ; 1 ou 2 sieges IA
contre les bots du jeu.
Avantage : --critic oracle = evaluateur qui voit les 4 mains, a l'entrainement seulement (la politique reste aveugle).
Depart : --start chaude (reseau exporte, colonnes nouvelles nulles), zero (reseau neuf), imite-2x256 ou imite-3x512r (reseau neuf de
cette taille qui imite d'abord les annonces du bot du jeu, memes donnes pour les deux tailles). Si --out existe, reprise complete
(reseau, optimiseurs, evaluateur, anciennes versions, compteurs).
Exploiteur : --cible etat.pt = part d'une copie de cette IA et apprend a un siege contre 3 copies figees d'elle (--start et les anciennes
versions ne servent plus). Bilan en plus : son gain sur la cible a ce siege, memes donnes et memes tirages. Plan : docs/ia-enchere-libre-plan-20261227.md.

Bilan (debut et fin, donnes neuves a chaque bilan, communes a tous les reglages) : points de l'IA a un siege contre le bot du
jeu a ce siege, sur 3 tables (EVAL_FIELDS, dont 2 profils jamais vus a l'entrainement) ;
frequence de ses bluffs (Solo 6 a 5 plis ou moins sur un emballage 8 adverse) ; remontees de 8 a 9 sur un Solo 6, par plis
surs ; gain d'un bluffeur force contre 3 IA (+2.26 contre 3 bots, docs/mesures/bluff-emballage9-20261227.md).

Usage : python -u scripts/train_free_bid.py --minutes 45 --start zero --out free_bid.pt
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

import torch
import torch.nn as nn

from agents import bid_ppo, expert_bot, oracle_critic, ppo
from agents.checkpoint_io import safe_save
from agents.network import PolicyValueNet
from engine.bidding import (
    _MISERE_BASE, _RAISE_TO_BASE, ACTION_PASS, ACTION_RAISE, LADDER, MISERE_ORDER, NUM_BID_ACTIONS, Bidding, bid_action_to_dict, legal_action_ids_with_hand,
    negatives_above, observation,
)
from engine.bid_summary import MAX_RANK
from engine.cards import NUM_CARDS, NUM_PLAYERS
from engine.trou import detect_trou
from engine.whisted import deal_whisted, gather_played, is_jeu_blanc
from scripts import ai_insights as game_ai
from scripts.bluff_ab import bluff_of, top_contract
from scripts.expert_bid_ab import load_game_ai
from scripts.raise_on_top_ab import points

ROUND_SECONDS = 20
IMITATION_EPOCHS, IMITATION_LR = 10, 1e-3
SMOOTHING = 0.01  # part laissee aux autres annonces legales : sans elle, le reseau imite ne tenterait plus rien
DEEP = 512
LR, MINIBATCH = 3e-4, 512
POOL_EVERY, POOL_MAX = 25, 20  # anciennes versions : une tous les 25 tours, 20 gardees au plus
EVAL_FIELDS = ("expert", "joueur_0927", "bruite25")
EVAL_SEED = 990_000_000
KEYS = sorted(LADDER, key=LADDER.get)
FLAGS = ("waited", "passed", "pass_parole", "raised")
SEAT_DIM = 8 + len(KEYS) + 8 + 1 + len(FLAGS) + 4 + 2
EXTRA_DIM = NUM_PLAYERS * SEAT_DIM


def full_observation(b, seat, hand):
    out = list(observation(b, seat, hand))
    for rel in range(NUM_PLAYERS):
        s = (seat + rel) % NUM_PLAYERS
        block = [0.0] * SEAT_DIM
        if b.own_suit[s] is not None:
            block[b.own_suit[s]] = 1.0
        ci = b.lie_contract_index[s]
        if ci != -1:
            c = b.contracts[ci]
            if c.get("suit") is not None:
                block[4 + c["suit"]] = 1.0
            block[8 + KEYS.index(b._ladder_key(c))] = 1.0
            block[-2] = float(c.get("spokesperson") == s)
            block[-1] = float(bool(c.get("parole_pending")))
        said, at = b.bid_summary[s], 8 + len(KEYS)
        block[at:-2] = [float(x) for x in said["proposed"] + said["emballed"]] + [said["max_rank"] / MAX_RANK] + [
            float(said[f]) for f in FLAGS] + [float(b.solo_only_suit[s] == x) for x in range(4)]
        out += block
    return out


def legal_mask(b, seat, hand):
    """Annonces offertes a un joueur humain (whist-4-it, bot_player.gd::offered_bid_actions) : legales pour le moteur, jamais
    sous le contrat en tete, pas de proposition que plus personne ne peut emballer. Se coucher = garder le Trou quand il est
    en tete. Lie a une misere : un id de misere = y monter directement (to_apply)."""
    ids = legal_action_ids_with_hand(b, seat, hand)
    ci = b.lie_contract_index[seat]
    target = None
    if ci != -1 and b.contracts[ci]["type"] in ("emballage", "solo"):
        target = expert_bot._raise_target(b, b.contracts[ci])
    mask = torch.zeros(NUM_BID_ACTIONS, dtype=torch.bool)
    for a in ids:
        info = bid_action_to_dict(a)
        if a == ACTION_RAISE:
            c = b.contracts[ci]
            ok = c["level"] + 1 >= target if target is not None else expert_bot.misere_on_top(b, negatives_above(c["kind"])[0])
        elif a >= _RAISE_TO_BASE:
            ok = info["level"] >= target
        elif info["action"] == "propose":
            ok = b.emballage_entry_level(info["suit"]) is not None and any(
                s != seat and b.active[s] and b.lie_contract_index[s] == -1 and b.solo_only_suit[s] is None for s in range(NUM_PLAYERS))
        else:
            ok = info["action"] != "misere" or expert_bot.misere_on_top(b, info["kind"])
        mask[a] = ok
    if ci != -1 and b.contracts[ci]["type"] == "misere":
        for i, kind in enumerate(MISERE_ORDER):
            if kind in negatives_above(b.contracts[ci]["kind"])[1:] and b.can_raise_misere_to(seat, kind):
                mask[_MISERE_BASE + i] = expert_bot.misere_on_top(b, kind)
    if b.can_keep_trou(seat):
        mask[ACTION_PASS] = True
    return mask


def to_apply(b, seat, action):
    info = bid_action_to_dict(action)
    ci = b.lie_contract_index[seat]
    if info["action"] == "misere" and ci != -1 and b.contracts[ci]["type"] == "misere":
        return expert_bot.RAISE_KIND, info["kind"]
    return action


class ResidualTrunk(nn.ModuleList):
    def forward(self, x):
        x = torch.tanh(self[0](x))
        for layer in self[1:]:
            x = x + torch.tanh(layer(x))
        return x


class DeepNet(PolicyValueNet):
    """3 couches de 512 avec raccourcis (retenu par l'essai 1, meme calcul que scripts/offline_inputs.py::Predictor)."""

    def __init__(self, obs_dim, action_dim):
        super().__init__(obs_dim, action_dim)
        self.trunk = ResidualTrunk([nn.Linear(obs_dim if i == 0 else DEEP, DEEP) for i in range(3)])
        self.policy_head, self.value_head = nn.Linear(DEEP, action_dim), nn.Linear(DEEP, 1)


def new_net(deep=False):
    dealt = Bidding(0)
    return (DeepNet if deep else PolicyValueNet)(len(full_observation(dealt, 0, list(range(13)))), NUM_BID_ACTIONS)


def warm_net():
    """Le reseau d'enchere exporte, meme calcul : colonnes ajoutees nulles."""
    old = game_ai.BIDDER.net.state_dict()
    net = new_net()
    sd = {k: v.clone() for k, v in old.items()}
    w = sd["trunk.0.weight"]
    sd["trunk.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], EXTRA_DIM)], dim=1)
    net.load_state_dict(sd)
    return net


def all_hands(hands, seat):
    """4 x 52, siege relatif : ce que voit l'evaluateur, jamais la politique."""
    x = torch.zeros(oracle_critic.ORACLE_DIM)
    for rel in range(NUM_PLAYERS):
        x[rel * NUM_CARDS + torch.tensor(hands[(seat + rel) % NUM_PLAYERS])] = 1.0
    return x


CURRENT_BOTS = False  # True : bots actuels du jeu (passe parole du 29/12, sans reseau d'annonce) ; False = table des tours 1 a 7


def bot_bid(b, seat, hand):
    if CURRENT_BOTS:
        return expert_bot.parole_rule(b, seat, hand, expert_bot.choose_bid(b, seat, hand))
    return game_ai.bid_route.route(expert_bot.choose_bid(b, seat, hand), game_ai.BIDDER.decide(b, seat, hand), hand, bidding=b)


def bot_action(b, seat, choice, mask):
    """Id offert par legal_mask qui fait la meme chose que l'annonce du bot, ou None. Proposition que plus personne ne peut
    emballer (6 % des annonces du bot, jamais offerte) : se coucher."""
    if choice == expert_bot.KEEP_TROU:
        choice = ACTION_PASS
    elif isinstance(choice, tuple) and choice[0] == expert_bot.RAISE_TO:
        level = b.contracts[b.lie_contract_index[seat]]["level"]
        choice = next((a for a in mask.nonzero().flatten().tolist() if a >= _RAISE_TO_BASE and bid_action_to_dict(a)["level"] == choice[1]),
                      ACTION_RAISE if choice[1] == level + 1 else None)
    elif isinstance(choice, tuple):
        choice = _MISERE_BASE + MISERE_ORDER.index(choice[1])
    elif bid_action_to_dict(choice)["action"] == "propose" and not mask[choice]:
        choice = ACTION_PASS
    return choice if choice is not None and mask[choice] else None


def auction(ai, hands, dealer, trou, steps=None, seen=None, forced=None, bluffs=None, plain=None, trace=None, taught=None,
            human=None, override=None):
    """ai : {siege: reseau}, les autres sieges sont des bots. steps[siege] : decisions a apprendre. seen : compteurs de
    comportement de l'IA. forced / bluffs : comme scripts/bluff_ab.py (bluffeur impose, puis couche ; occasions relevees).
    plain : siege tenu par le bot du jeu, quel que soit le profil actif de la table.
    trace : liste remplie de (siege, annonce, contrat en tete avant l'annonce).
    taught : liste remplie de (siege, observation, masque, id de l'annonce du bot ou None).
    human : (siege, profil), humain simule : regles du profil, ni routage ni reseau. (siege, profil, reseau) : une fois lie dans un
    emballage, ses annonces (monter d'un cran, sauter, passer) sont tirees par ce reseau. override(b, siege, masque, annonce) -> annonce
    de l'IA gardee ou remplacee."""
    b = Bidding(dealer)
    if trou is not None:
        members = (trou["declarer"], trou["partner"])
        bots = expert_bot.trou_speakers(trou, hands)
        b.seed_trou(trou, tuple(s for s in members if s in ai or s in bots))
    bluffed = False
    while not b.finished:
        seat, hand = b.turn, hands[b.turn]
        if bluffed and seat == forced[0]:
            choice = ACTION_PASS
        elif seat in ai:
            mask = legal_mask(b, seat, hand)
            obs = torch.tensor(full_observation(b, seat, hand), dtype=torch.float32)
            with torch.no_grad():
                action, logp, value = ai[seat].act(obs, mask)
            if override is not None:
                action = override(b, seat, mask, action)
            choice = to_apply(b, seat, action)
            if steps is not None and seat in steps:
                steps[seat].append((obs, mask, action, logp, value))
            if seen is not None and (steps is None or seat in steps):
                record(seen, b, seat, hand, action)
        elif human is not None and seat == human[0]:
            ci = b.lie_contract_index[seat]
            if len(human) > 2 and ci != -1 and b.contracts[ci]["type"] == "emballage":
                obs = torch.tensor(full_observation(b, seat, hand), dtype=torch.float32)
                with torch.no_grad():
                    choice = to_apply(b, seat, human[2].act(obs, legal_mask(b, seat, hand))[0])
            else:
                expert_bot.set_bid_params(human[1])
                choice = expert_bot.choose_bid(b, seat, hand)
                expert_bot.set_bid_params({})
        elif seat == plain:
            field = {k: getattr(expert_bot, k) for k in expert_bot._BID_DEFAULTS}
            expert_bot.set_bid_params({})
            choice = bot_bid(b, seat, hand)
            expert_bot.set_bid_params(field)
        else:
            choice = bot_bid(b, seat, hand)
            if taught is not None:
                mask = legal_mask(b, seat, hand)
                taught.append((seat, torch.tensor(full_observation(b, seat, hand), dtype=torch.float32), mask, bot_action(b, seat, choice, mask)))
        if choice == ACTION_PASS and (bluffs is not None or forced is not None and seat == forced[0] and not bluffed):
            option = bluff_of(b, seat, hand)
            if option is not None and bluffs is not None:
                bluffs.setdefault(seat, option)
            if option is not None and forced is not None:
                choice, bluffed = forced[1], True
        if trace is not None:
            trace.append((seat, choice, top_contract(b)))
        ok = b.keep_trou(seat) if choice == ACTION_PASS and b.can_keep_trou(seat) else expert_bot.apply_choice(b, seat, choice)
        if not ok:
            raise AssertionError("enchere illegale %r siege %d" % (choice, seat))
    return b


def record(seen, b, seat, hand, choice):
    option = bluff_of(b, seat, hand)
    if option is not None:
        info = bid_action_to_dict(choice)
        seen["bluff possible"] += 1
        seen["bluff fait"] += info["action"] == "solo" and expert_bot.estimate_tricks(hand, info["suit"]) <= 5
    ci = b.lie_contract_index[seat]
    if ci != -1:
        c, top = b.contracts[ci], top_contract(b)
        if c["type"] == "emballage" and c["level"] == 8 and seat == c["spokesperson"] and b._ladder_key(top) == "solo-6":
            own = min(6, max(2, expert_bot.estimate_tricks(hand, c["suit"])))
            seen[("solo6", own)] += 1
            did = bid_action_to_dict(choice)["action"]  # passe parole : c'est le proposeur qui montera ou se couchera
            seen[("parole", own)] += did == "pass_parole"
            seen[("remonte", own)] += did not in ("pass", "pass_parole")


def deals(rng):
    """Donnes a la suite : paquet de la donne precedente, comme en jeu. L'appelant rend le paquet par send()."""
    pack = None
    while True:
        dealer = rng.randrange(NUM_PLAYERS)
        hands = deal_whisted(pack, dealer, rng)
        pack = None
        if not is_jeu_blanc(hands):
            pack = yield hands, dealer, detect_trou(hands)


def next_pack(b, game, dealer):
    return None if b.general_pass else gather_played(game, dealer)


def load(state):
    torch.set_num_threads(1)
    net = new_net(deep="trunk.1.weight" in state)
    net.load_state_dict(state)
    net.eval()
    return net


def pick_table(rng, net, past, target=None):
    """-> ({siege: reseau}, sieges qui apprennent)."""
    if target is not None:
        seat = rng.randrange(NUM_PLAYERS)
        return {s: net if s == seat else target for s in range(NUM_PLAYERS)}, [seat]
    kind = rng.random()
    if kind < 1 / 3:
        return {s: net for s in range(NUM_PLAYERS)}, range(NUM_PLAYERS)
    learners = rng.sample(range(NUM_PLAYERS), rng.choice((1, 2)))
    if kind < 2 / 3 and past is not None:
        return {s: net if s in learners else past for s in range(NUM_PLAYERS)}, learners
    return {s: net for s in learners}, learners


def collect(args):
    state, past_state, target_state, seed, seconds = args
    net, rng = load(state), random.Random(seed)
    past = load(past_state) if past_state is not None else None
    target = load(target_state) if target_state is not None else None
    torch.manual_seed(seed)
    rows, n = {k: [] for k in ("obs", "mask", "hands", "action", "logp", "value", "ret", "last")}, 0
    source = deals(rng)
    item, end = next(source), time.time() + seconds
    while time.time() < end:
        hands, dealer, trou = item
        ai, learners = pick_table(rng, net, past, target)
        steps = {s: [] for s in learners}
        b = auction(ai, hands, dealer, trou, steps)
        pts, game = points(b, hands, dealer)
        for s in learners:
            cards = all_hands(hands, s)
            for i, (obs, mask, action, logp, value) in enumerate(steps[s]):
                for k, v in zip(rows, (obs, mask, cards, action, logp, value, pts[s], i == len(steps[s]) - 1)):
                    rows[k].append(v)
        n += 1
        item = source.send(next_pack(b, game, dealer))
    return n, {k: (torch.stack(v) if torch.is_tensor(v[0]) else torch.tensor(v)).numpy() for k, v in rows.items()}


def lessons(args):
    """Annonces du bot du jeu aux 4 sieges, avec les points du siege."""
    seed, count = args
    torch.set_num_threads(1)
    rng = random.Random(seed)
    rows, skipped = {k: [] for k in ("obs", "mask", "action", "ret")}, 0
    source = deals(rng)
    item = next(source)
    for _ in range(count):
        hands, dealer, trou = item
        taught = []
        b = auction({}, hands, dealer, trou, taught=taught)
        pts, game = points(b, hands, dealer)
        for seat, obs, mask, action in taught:
            if action is None:
                skipped += 1
                continue
            for k, v in zip(rows, (obs, mask, action, float(pts[seat]))):
                rows[k].append(v)
        item = source.send(next_pack(b, game, dealer))
    return skipped, {k: (torch.stack(v) if torch.is_tensor(v[0]) else torch.tensor(v)).numpy() for k, v in rows.items()}


def imitate(net, data):
    """Politique : annonce du bot ; valeur : points du siege. Le dernier dixieme des donnes sert de controle."""
    opt = torch.optim.Adam(net.parameters(), lr=IMITATION_LR)
    n = len(data["action"]) * 9 // 10
    total, step = IMITATION_EPOCHS * math.ceil(n / MINIBATCH), 0

    def log_probs(idx):
        logits, value = net(data["obs"][idx])
        return torch.log_softmax(logits.masked_fill(~data["mask"][idx], -1e9), 1), value

    for _ in range(IMITATION_EPOCHS):
        for idx in torch.randperm(n).split(MINIBATCH):
            for g in opt.param_groups:
                g["lr"] = IMITATION_LR * (1 + math.cos(math.pi * step / total)) / 2
            logp, value = log_probs(idx)
            mask = data["mask"][idx]
            chosen = logp.gather(1, data["action"][idx].unsqueeze(1)).squeeze(1)
            others = logp.masked_fill(~mask, 0).sum(1) / mask.sum(1)
            loss = -((1 - SMOOTHING) * chosen + SMOOTHING * others).mean() + ppo.VALUE_COEF * (
                (value - data["ret"][idx] / bid_ppo.RETURN_SCALE) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    with torch.no_grad():
        logp, value = log_probs(slice(n, None))
    ret = data["ret"][n:]
    p = logp.exp()
    return (float((logp.argmax(1) == data["action"][n:]).float().mean()), float(-(p * logp).sum(1).mean()),
            1 - float((ret - value * bid_ppo.RETURN_SCALE).var() / ret.var()))


def advantages(ret, last, values):
    """GAE par siege et par donne (decisions consecutives, close par `last`) ; points a la derniere decision."""
    out, running = [0.0] * len(ret), 0.0
    for t in reversed(range(len(ret))):
        if last[t]:
            running = ret[t] - values[t]
        else:
            running = values[t + 1] - values[t] + bid_ppo.GAE_LAMBDA * running
        out[t] = running
    return out


def same_auction(a, b):
    """Meme jeu de la carte ensuite (deterministe) : inutile de le rejouer."""
    return a.general_pass == b.general_pass and a.locked_contract == b.locked_contract and a.bid_summary == b.bid_summary


def evaluate(args):
    state, seed, seconds = args
    net = load(state)
    out = {"gain": {f: [] for f in EVAL_FIELDS}, "bluffeur": [], "bots": collections.Counter(), "entre elles": collections.Counter()}
    for k, field in enumerate(EVAL_FIELDS):
        rng = random.Random(seed * 10 + k)  # une suite par table : memes donnes quelle que soit la vitesse de la machine
        torch.manual_seed(seed * 10 + k)
        expert_bot.set_bid_params(expert_bot.PROFILES[field])
        source = deals(rng)
        item, end = next(source), time.time() + seconds / len(EVAL_FIELDS)
        while time.time() < end:
            hands, dealer, trou = item
            seat = rng.randrange(NUM_PLAYERS)
            ref_b = auction({}, hands, dealer, trou, plain=seat)
            ref, game = points(ref_b, hands, dealer)
            b = auction({seat: net}, hands, dealer, trou, seen=out["bots"] if field == "expert" else None)
            out["gain"][field].append(0.0 if same_auction(b, ref_b) else points(b, hands, dealer)[0][seat] - ref[seat])
            if field == "expert":
                auction({s: net for s in range(NUM_PLAYERS)}, hands, dealer, trou, seen=out["entre elles"])
                others, bluffs = {s: net for s in range(NUM_PLAYERS) if s != seat}, {}
                draw = rng.randrange(2 ** 31)  # memes tirages dans les deux encheres : identiques jusqu'au bluff
                torch.manual_seed(draw)
                base = auction(others, hands, dealer, trou, bluffs=bluffs)
                if seat in bluffs:
                    torch.manual_seed(draw)
                    forced = auction(others, hands, dealer, trou, forced=(seat, bluffs[seat][0]))
                    out["bluffeur"].append(points(forced, hands, dealer)[0][seat] - points(base, hands, dealer)[0][seat])
            item = source.send(next_pack(ref_b, game, dealer))
    expert_bot.set_bid_params({})
    return out


def against_target(args):
    """Exploiteur a un siege contre 3 copies de la cible, moins la cible a ce siege : memes donnes, memes tirages."""
    state, target_state, seed, seconds = args
    net, target, rng = load(state), load(target_state), random.Random(seed)
    gains, seen = [], {"exploiteur": collections.Counter(), "cible": collections.Counter()}
    source = deals(rng)
    item, end = next(source), time.time() + seconds
    while time.time() < end:
        hands, dealer, trou = item
        seat, draw, played = rng.randrange(NUM_PLAYERS), rng.randrange(2 ** 31), {}
        for who, player in (("cible", target), ("exploiteur", net)):
            torch.manual_seed(draw)
            played[who] = auction({s: player if s == seat else target for s in range(NUM_PLAYERS)}, hands, dealer, trou,
                                  steps={seat: []}, seen=seen[who])
        ref, game = points(played["cible"], hands, dealer)
        b = played["exploiteur"]
        gains.append(0.0 if same_auction(b, played["cible"]) else points(b, hands, dealer)[0][seat] - ref[seat])
        item = source.send(next_pack(played["cible"], game, dealer))
    return gains, seen


def bilan_target(pool, workers, net, target, name, seconds, number):
    parts = pool.map(against_target, [(net.state_dict(), target, EVAL_SEED + 5_000_000 + number * 100 + i, seconds) for i in range(workers)])
    print("=== BILAN EXPLOITEUR %s ===" % name)
    print("  exploiteur a un siege contre 3 cibles, moins la cible a ce siege (points/donne) :", mean([x for g, _ in parts for x in g]))
    for who in ("cible", "exploiteur"):
        c = sum((s[who] for _, s in parts), collections.Counter())
        print("  %s : bluff Solo 6 %d fois sur %d occasions (%.1f %%)" % (
            who, c["bluff fait"], c["bluff possible"], 100.0 * c["bluff fait"] / max(1, c["bluff possible"])), flush=True)


def mean(xs):
    if len(xs) < 2:
        return "n %d" % len(xs)
    m = sum(xs) / len(xs)
    return "%+.3f +-%.3f (n %d)" % (m, math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs)), len(xs))


def bilan(pool, workers, net, name, seconds, number):
    parts = pool.map(evaluate, [(net.state_dict(), EVAL_SEED + number * 100 + i, seconds) for i in range(workers)])
    print("=== BILAN %s ===" % name)
    for f in EVAL_FIELDS:
        print("  IA a un siege, contre le bot du jeu a ce siege, table %s (points/donne) :" % f, mean([x for p in parts for x in p["gain"][f]]))
    print("  bluffeur force contre 3 IA (contre 3 bots : +2.26) :", mean([x for p in parts for x in p["bluffeur"]]))
    for table in ("bots", "entre elles"):
        c = sum((p[table] for p in parts), collections.Counter())
        print("  table %s : bluff Solo 6 %d fois sur %d occasions (%.1f %%) ; remontee / passe parole sur Solo 6 par plis surs : %s" % (
            table, c["bluff fait"], c["bluff possible"], 100.0 * c["bluff fait"] / max(1, c["bluff possible"]),
            ", ".join("%d%s : %.0f / %.0f %% (n %d)" % (
                k, "-" if k == 2 else "+" if k == 6 else "", 100.0 * c[("remonte", k)] / c[("solo6", k)],
                100.0 * c[("parole", k)] / c[("solo6", k)], c[("solo6", k)]) for k in range(2, 7) if c[("solo6", k)])), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=45)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--start", choices=("chaude", "zero", "imite-2x256", "imite-3x512r"), default="zero")
    p.add_argument("--lessons", type=int, default=12000, help="depart imite : donnes du bot par processus")
    p.add_argument("--out", default="free_bid.pt")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--critic", choices=("oracle", "aveugle"), default="oracle")
    p.add_argument("--entropy", type=float, default=0.05)
    p.add_argument("--entropy-half", type=float, default=0, help="donnes pour diviser l'entropie par 2 (0 = constante)")
    p.add_argument("--cible", help="etat .pt d'une IA libre : entraine un exploiteur contre elle")
    a = p.parse_args()
    end = time.time() + 60 * a.minutes
    load_game_ai(a.weights)
    torch.manual_seed(a.seed)
    target = torch.load(a.cible, map_location="cpu")["net"] if a.cible else None
    net = load(target).train() if a.cible else warm_net() if a.start == "chaude" else new_net(deep=a.start == "imite-3x512r")
    critic = oracle_critic.OracleCritic(net.trunk[0].in_features)
    opt, critic_opt = torch.optim.Adam(net.parameters(), lr=LR), torch.optim.Adam(critic.parameters(), lr=oracle_critic.LR)
    past, total, rounds, bilans = [], 0, 0, 0
    if os.path.exists(a.out):
        ck = torch.load(a.out, map_location="cpu")
        net.load_state_dict(ck["net"])
        critic.load_state_dict(ck["critic"])
        opt.load_state_dict(ck["optimizer"])
        critic_opt.load_state_dict(ck["critic_optimizer"])
        torch.set_rng_state(ck["rng"])
        past, total, rounds, bilans = ck["past"], ck["deals"], ck["rounds"], ck["bilans"]
        print("reprise : %d donnes, %d tours, %d anciennes versions" % (total, rounds, len(past)), flush=True)

    def save():
        safe_save({"net": net.state_dict(), "optimizer": opt.state_dict(), "critic": critic.state_dict(),
                   "critic_optimizer": critic_opt.state_dict(), "rng": torch.get_rng_state(), "past": past, "deals": total,
                   "rounds": rounds, "bilans": bilans, "args": vars(a)}, a.out)

    label = "exploiteur" if a.cible else a.start
    first_s, eval_s = 60 * a.minutes / 30, 60 * a.minutes / 6  # le bilan de fin decide, celui de depart situe
    context = mp.get_context("fork" if sys.platform != "win32" else "spawn")
    # shortcut: sous Windows, un seul processus (essai) ; passer a fork des que l'entrainement tourne sous Linux
    pool = context.Pool(a.workers) if sys.platform != "win32" else type("Seq", (), {"map": staticmethod(lambda f, xs: [f(x) for x in xs])})

    def report(name, seconds, number):
        if a.cible:
            seconds /= 2
            bilan_target(pool, a.workers, net, target, name, seconds, number)
        bilan(pool, a.workers, net, name, seconds, number)

    if not rounds and not a.cible and a.start.startswith("imite"):
        t = time.time()
        parts = pool.map(lessons, [(970_000_000 + a.seed * 1000 + i, a.lessons) for i in range(a.workers)])
        data = {k: torch.cat([torch.from_numpy(d[k]) for _, d in parts]) for k in parts[0][1]}
        collected = time.time() - t
        torch.set_num_threads(a.workers)
        same, entropy, explained = imitate(net, data)
        print("imitation : %d annonces du bot (%d sans equivalent), meme annonce %.1f %%, entropie %.3f, part des points expliquee %.2f "
              "(collecte %.0f s, apprentissage %.0f s)" % (len(data["action"]), sum(n for n, _ in parts), 100 * same, entropy, explained,
                                                           collected, time.time() - t - collected), flush=True)
        del parts, data
    if not rounds:
        report("depart (%s)" % label, first_s, bilans)
        bilans += 1
    while time.time() < end - eval_s - 1.5 * ROUND_SECONDS:
        rng = random.Random(a.seed * 10_000_000 + rounds)
        if rounds % POOL_EVERY == 0:
            if len(past) == POOL_MAX:
                past.pop(rng.randrange(1, POOL_MAX - 1))
            past.append({k: v.clone() for k, v in net.state_dict().items()})
        rounds += 1
        parts = pool.map(collect, [(net.state_dict(), rng.choice(past), target, a.seed * 10_000_000 + rounds * 100 + i,
                                    min(ROUND_SECONDS, eval_s)) for i in range(a.workers)])
        total += sum(n for n, _ in parts)
        cat = {k: torch.cat([torch.from_numpy(d[k]) for _, d in parts]) for k in parts[0][1]}
        torch.set_num_threads(a.workers)
        ret, seen = cat["ret"].tolist(), torch.cat([cat["obs"], cat["hands"]], dim=1)
        with torch.no_grad():
            values = (critic(seen) if a.critic == "oracle" else cat["value"]) * bid_ppo.RETURN_SCALE
        adv = advantages(ret, cat["last"].tolist(), values.tolist())
        explained = 1 - float((cat["ret"] - values).var() / cat["ret"].var())
        entropy_coef = a.entropy / (1 + total / a.entropy_half) if a.entropy_half else a.entropy
        s = ppo.update(net, opt, list(cat["obs"]), list(cat["mask"]), cat["action"].tolist(), list(cat["logp"]), ret, adv,
                       return_scale=bid_ppo.RETURN_SCALE, minibatch_size=MINIBATCH, entropy_coef=entropy_coef)
        if a.critic == "oracle":  # apres les avantages : l'evaluateur ne note jamais des donnes qu'il vient d'apprendre
            oracle_critic.update(critic, critic_opt, list(seen), ret, bid_ppo.RETURN_SCALE)
        save()
        if rounds % 5 == 1:
            print("tour %d : %d donnes, %d decisions, entropie %.3f (coef %.4f), part des points expliquee %.2f" % (
                rounds, total, len(ret), s["entropy"], entropy_coef, explained), flush=True)
    bilans += 1
    save()  # avant le bilan : un plantage de mesure ne perd rien
    report("fin (%s, %d donnes)" % (label, total), eval_s, bilans - 1)
    print("FREE_BID_DONE")


if __name__ == "__main__":
    main()
