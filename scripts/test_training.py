"""L'entrainement apprend-il de la bonne chose ? Recompense, notes, mains imaginees, reprise, observation, passe parole. Moins d'une minute.
Ne depend que des resultats, pas de l'ecriture du code. Usage : python scripts/test_training.py [dossier des poids]"""

import collections
import os
import random
import sys
import tempfile

sys.path.insert(0, ".")

import numpy as np
import torch

from engine.bidding import ACTION_PASS, ACTION_PASS_PAROLE, Bidding, bid_action_to_dict
from engine.cards import NUM_PLAYERS
from engine.observation import OBS_DIM, build_fast_into
from scripts import bid_margin as m
from scripts import train_free
from scripts import train_free_bid as t
from scripts.expert_bid_ab import load_game_ai
from scripts.train import dispatch_play_phase2

WEIGHTS = sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame"
load_game_ai(WEIGHTS)
torch.manual_seed(1)
rng = random.Random(1)
source = t.deals(rng)


def contracts(n):
    """n donnes annoncees par les bots, Trou et redonnes exclus."""
    while n:
        hands, dealer, trou = next(source)
        b = t.auction({}, hands, dealer, None) if trou is None else None
        if b is not None and not b.general_pass:
            n -= 1
            yield hands, dealer, b


# 1. Recompense : la derniere carte de chaque siege recoit les points de CE siege.
seen = collections.Counter()
nets = train_free.new_nets()
for hands, dealer, b in contracts(8):
    train_free.next_contract = lambda chain, r: (hands, dealer, True, b)
    for seat in range(NUM_PLAYERS):
        buffers = {role: collections.defaultdict(list) for role in train_free.PLAY_ROLES}
        chain = train_free.DeckChain(1.0, rng)
        points = train_free.play_training_deal(chain, rng, {s: nets for s in range(NUM_PLAYERS)}, {seat}, buffers)
        (buf,) = [x for x in buffers.values() if x["ret"]]
        assert abs(buf["ret"][0] - points[seat]) < 1e-3, (seat, buf["ret"][0], points)
        seen["voisin different"] += points[seat] != points[(seat + 1) % NUM_PLAYERS]
assert seen["voisin different"] >= 8

# 2. Observation : la version rapide egale la version de reference, et tourner la table ne change pas ce que voit un joueur.
def fast(game, seat):
    out = np.zeros(OBS_DIM, dtype=np.float32)
    build_fast_into(out, game, seat)
    return out


def turned(contract):
    move = lambda s: None if s is None else (s + 1) % NUM_PLAYERS
    c = dict(contract)
    c.update({k: move(c[k]) for k in ("declarer", "partner") if k in c})
    if "declarers" in c:
        c["declarers"] = [move(s) for s in c["declarers"]]
    return c


for hands, dealer, b in contracts(8):
    c, last = b.locked_contract, NUM_PLAYERS - 1
    one = dispatch_play_phase2(c, [list(h) for h in hands], dealer, b.bid_summary, True)
    two = dispatch_play_phase2(turned(c), [list(hands[s - 1]) for s in range(NUM_PLAYERS)], (dealer + 1) % NUM_PLAYERS,
                               [b.bid_summary[s - 1] for s in range(NUM_PLAYERS)], True)
    while not one.done:
        seat = one.turn
        assert two.turn == (seat + 1) % NUM_PLAYERS
        assert np.array_equal(fast(one, seat), np.asarray(one.observation(seat), dtype=np.float32))
        assert np.array_equal(fast(one, seat), fast(two, two.turn))
        card = rng.choice([x for x, ok in enumerate(one.legal_action_mask(seat)) if ok])
        one.step(seat, card), two.step(two.turn, card)

# 3. Notes : si les mains imaginees sont les vraies, la note d'une annonce est son gain reel, signe compris.
class Sure(torch.nn.Module):
    """Le reseau du jeu, qui prend toujours son annonce preferee : plus de hasard entre la note et le gain reel."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        logits, value = self.net(x)
        return logits * 1e4, value


torch.set_grad_enabled(False)
net = t.warm_net().eval()
m.STATE.update(tries=8, keep=2, shapes=collections.defaultdict(lambda: 1.0))
imagine, real_bid = m.imagine, m.bid
checked = 0
for hands, dealer, _ in contracts(40):
    m.imagine = lambda *args: ([hands] * 2, 2.0, 1.0)
    log, table = [], {0: Sure(net)}
    b = m.finish(Bidding(dealer), hands, table, log)
    pts = m.points(b, hands, dealer)[0][0]
    for i, entry in enumerate(log):
        if entry[1] != 0:
            continue
        soft = m.legal_mask(entry[0], 0, hands[0]).float()  # toutes les annonces offertes sont notables
        step = m.study(entry[:4] + (soft,), log[:i], hands, dealer, table, b, pts, 1, random.Random(1))
        for _, _, note, _, real in step["notees"] if step else ():
            assert abs(note - real) < 1e-6, (note, real)
            checked += real != 0
        break
m.imagine = imagine
assert checked >= 10, checked

# 4. Mains imaginees : une main avec laquelle le bot aurait annonce autre chose pese bien moins que la vraie.
checked = 0
for hands, dealer, _ in contracts(12):
    log = []
    m.finish(Bidding(dealer), hands, {}, log)
    before, seat, choice = log[0][:3]
    others = [h for h in hands if t.bot_bid(before, seat, h) != choice]
    if others:
        true, *wrong = m.likelihoods(seat, [hands[seat]] + others, log[:1], {})[0]
        assert all(w <= true / 10 for w in wrong), (true, wrong)
        checked += 1
assert checked >= 5, checked

# 5. Passe parole : le proposeur repond une fois ; ensuite le duo ne parle plus jamais.
answered = 0
for _ in range(3000):
    b, done = Bidding(rng.randrange(NUM_PLAYERS)), set()
    while not b.finished:
        seat, ids = b.turn, b.legal_action_ids(b.turn)
        assert seat not in done, "le duo reparle apres sa reponse"
        c = b.contracts[b.lie_contract_index[seat]] if b.lie_contract_index[seat] != -1 else {}
        answering = c.get("parole_pending", False)
        pack = [a for a in ids if bid_action_to_dict(a)["action"] == "emballer"]
        pool = [ACTION_PASS_PAROLE] if ACTION_PASS_PAROLE in ids else pack or [a for a in ids if a != ACTION_PASS] or ids
        a = rng.choice(pool if rng.random() < 0.7 else ids)
        assert b.apply(seat, a)
        if answering and b.last_action[seat] == "raise":
            done |= {c["declarer"], c["partner"]}
            answered += 1
assert answered > 50, answered

# 6. Reprise : relancer sur un etat enregistre, sans temps pour apprendre, rend exactement le meme etat.
torch.set_grad_enabled(True)
start = t.new_net()
critic = t.oracle_critic.OracleCritic(start.trunk[0].in_features)
opt, critic_opt = torch.optim.Adam(start.parameters(), lr=t.LR), torch.optim.Adam(critic.parameters(), lr=t.oracle_critic.LR)
for x, o in ((start, opt), (critic, critic_opt)):
    sum(p.square().sum() for p in x.parameters()).backward()
    o.step()
state = {"net": start.state_dict(), "optimizer": opt.state_dict(), "critic": critic.state_dict(), "critic_optimizer": critic_opt.state_dict(),
         "rng": torch.get_rng_state(), "past": [start.state_dict()], "deals": 123, "rounds": 7, "bilans": 2}


def same(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(same, a, b))
    return a == b


t.bilan = lambda *args: None  # la mesure de fin n'est pas l'objet du test
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "etat.pt")
    torch.save(state, path)
    sys.argv = ["train_free_bid.py", "--minutes", "0", "--workers", "1", "--weights", WEIGHTS, "--out", path]
    t.main()
    after = torch.load(path, map_location="cpu")
lost = [k for k in state if k != "bilans" and not same(state[k], after[k])]
assert not lost, "perdu a la reprise : %s" % lost
print("OK")
