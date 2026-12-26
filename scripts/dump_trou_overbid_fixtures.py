"""Fixtures de parite de la regle « un bot membre du Trou annonce au-dessus » (expert_bot.trou_overbid / trou_speakers) :
encheres completes par 4 ExpertBot, Trou seede avec les seuls bots qui ont une annonce. Donnes biaisees (les mains
concernees sont trop rares au hasard) ; un Trou sur 20 sans annonce est garde aussi.

bids : [siege, id d'action] ou [siege, "raise_to" | "raise_kind", valeur] ou [siege, "keep"], comme
expert_bot_parity.json ; trou.anchor_card = id 0..51.
Usage : python scripts/dump_trou_overbid_fixtures.py  -> godot_export/trou_overbid_cases.json
"""

import collections
import json
import random
import sys

sys.path.insert(0, ".")

from agents import expert_bot
from engine.bidding import Bidding, bid_action_to_dict
from engine.trou import detect_trou

SEED = 20261227
PER_KIND = 60
KINDS = 5  # muet, abondance 10 et 11 du joueur aux As, abondance 10 et etalee du bouche-trou
OUT = "godot_export/trou_overbid_cases.json"


def biased_deal(rng):
    """Une main longue et haute dans une couleur, ou toute en petites cartes ; le reste au hasard."""
    deck = list(range(52))
    rng.shuffle(deck)
    if rng.random() < 0.3:
        deck.sort(key=lambda c: c % 13 + rng.random() * 5)
    else:
        suit = rng.randrange(4)
        long = [suit * 13 + r for r in range(12, 12 - rng.randrange(7, 12), -1)]
        aces = [s * 13 + 12 for s in range(4) if s != suit and rng.random() < 0.6]
        first = long + aces
        deck = first + [c for c in deck if c not in first]
    rest = deck[13:]
    rng.shuffle(rest)
    hands = [sorted(deck[:13])] + [sorted(rest[i:i + 13]) for i in (0, 13, 26)]
    rng.shuffle(hands)
    return hands


def main():
    rng = random.Random(SEED)
    cases, kinds = [], collections.Counter()
    for _ in range(3000000):
        if len(kinds) == KINDS and min(kinds.values()) >= PER_KIND:
            break
        dealer = rng.randrange(4)
        hands = biased_deal(rng)
        trou = detect_trou(hands)
        if trou is None:
            continue
        asked = expert_bot.trou_speakers(trou, hands)
        tags = []
        for seat in asked:
            info = bid_action_to_dict(expert_bot.trou_overbid(hands[seat], seat == trou["declarer"]))
            tags.append("%s %s" % ("declarer" if seat == trou["declarer"] else "partner", info.get("level") or info["kind"]))
        if not tags and rng.random() < 0.05:
            tags = ["muet"]
        if all(kinds[t] >= PER_KIND for t in tags):
            continue
        kinds.update(tags)
        b = Bidding(dealer)
        b.seed_trou(trou, asked)
        bids = []
        while not b.finished:
            seat = b.turn
            choice = expert_bot.apply_bid(b, seat, hands[seat])
            bids.append([seat, *choice] if isinstance(choice, tuple) else [seat, choice])
        c = b.locked_contract
        cases.append({"dealer": dealer, "hands": hands, "trou": trou, "asked": list(asked), "bids": bids,
                      "contract": None if c is None else {k: c[k] for k in ("type", "level", "kind", "declarer") if k in c}})
    assert len(kinds) == KINDS and min(kinds.values()) >= PER_KIND, kinds
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, "cases": cases}, f, separators=(",", ":"))
    print("%d encheres -> %s ; %s" % (len(cases), OUT, dict(kinds)))


if __name__ == "__main__":
    main()
