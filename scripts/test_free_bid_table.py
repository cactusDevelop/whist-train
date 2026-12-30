"""Verifie scripts/free_bid_table.py (moins d'une minute). Usage : python scripts/test_free_bid_table.py [dossier des poids]"""

import random
import sys
from types import SimpleNamespace

sys.path.insert(0, ".")

import torch

from agents import expert_bot
from scripts import free_bid_table as f
from scripts.expert_bid_ab import load_game_ai, play_deal

load_game_ai(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame")
torch.set_grad_enabled(False)

# Tours des versions enregistrees : meme regle que l'entrainement (20 versions, la premiere et la derniere gardees).
got = f.ages(1, 1696)
assert len(got) == 20 and got[0] == 0 and got[-4:] == [1575, 1625, 1650, 1675], got
assert f.average([{"w": torch.tensor([1.0, 3.0])}, {"w": torch.tensor([3.0, 5.0])}])["w"].tolist() == [2.0, 4.0]

# Issue d'une donne pour le siege 0.
def fake(final, contracts=(), proposed=False):
    summary = [{"proposed": [proposed and s == 0]} for s in range(4)]
    return SimpleNamespace(general_pass=final is None, locked_contract=final, contracts=list(contracts), bid_summary=summary)


pack, solo = {"type": "emballage", "level": 8, "declarer": 0, "partner": 2}, {"type": "solo", "level": 6, "declarer": 2}
for b, decl, want, role in (
        (fake(None), set(), "redonne", ""), (fake(pack, [pack]), {0, 2}, "avec lui, emballage-8", "proposeur"),
        (fake({**pack, "declarer": 2, "partner": 0}), {0, 2}, "avec lui, emballage-8", "emballeur"),
        (fake(solo, [pack, solo]), {2}, "contre lui, son ex-partenaire declarant", ""),
        (fake({**solo, "declarer": 1}, [pack], True), {1}, "contre lui, son emballage depasse", ""),
        (fake(solo, [solo], True), {2}, "contre lui, propose sans etre emballe", ""), (fake(solo, [solo]), {2}, "contre lui, n'a pas propose", "")):
    assert (f.place(b, 0, decl), f.role_of(b, 0, decl)) == (want, role), (want, f.place(b, 0, decl))
mix = f.same_mix({"bots": {8: [1, 1, 1, 0], 9: [1, 0]}, "IA": {8: [1, 0], 9: [0, 0, 0, 0]}}, floor=1)
assert [round(x, 4) for x in mix] == [-0.3333, -0.4167, 1, 1], mix

# Temperature 0 = annonce la plus probable, et le tirage consomme autant de hasard.
net = f.warm_net().eval()
obs, mask = torch.zeros(net.trunk[0].in_features), torch.ones(net.policy_head.out_features, dtype=torch.bool)
after = []
for temperature in (0, 0.5, 1.0):
    torch.manual_seed(3)
    action = f.Player(net, temperature).act(obs, mask)[0]
    after.append(torch.rand(1).item())
    assert temperature or action == int(net(obs.unsqueeze(0))[0].argmax())
assert len(set(after)) == 1, after

# Les bots de cette table restent ceux d'avant le 29/12 (bot_bid, sans parole_rule), pour comparer les tours entre eux.
expert_bot.PAROLE_OPEN = expert_bot._BID_DEFAULTS["PAROLE_OPEN"] = False
# Bras "bots" : meme table que le champ jeu_<profil> deja valide (expert_bid_ab.play_deal), points a somme nulle.
rng, n = random.Random(5), 0
source = f.deals(rng)
item = next(source)
while n < 60:
    hands, dealer, trou = item
    human = (rng.randrange(4), expert_bot.PROFILES[f.HUMANS[n % 3]])
    b = f.auction({}, hands, dealer, trou, human=human)
    pts, game, _ = f.play(b, hands, dealer, human)
    if trou is None:
        ref, contract, _ = play_deal([list(h) for h in hands], dealer, True, [human[1] if s == human[0] else {} for s in range(4)], True, human[0])
        assert list(pts) == list(ref) and (contract is None) == b.general_pass, (pts, ref)
        n += 1
    assert abs(sum(pts)) < 1e-6, pts
    item = source.send(f.next_pack(b, game, dealer))
print("OK (%d donnes identiques a play_deal)" % n)
