"""expert_bot.parole_rule = la regle mesuree « niveau, au minimum » (scripts/parole_table.py), donne par donne ; moins d'une minute.
Usage : python scripts/test_parole_rule.py [dossier des poids]"""

import random
import sys

sys.path.insert(0, ".")

from agents import bid_route, expert_bot
from engine.bidding import Bidding
from engine.trou import detect_trou
from engine.whisted import deal_whisted, is_jeu_blanc
from scripts import ai_insights as game_ai
from scripts import parole_table as t
from scripts.expert_bid_ab import load_game_ai

load_game_ai(sys.argv[1] if len(sys.argv) > 1 else "godot_weights_ingame")
rng, changed = random.Random(29), 0
for _ in range(400):
    hands, dealer = deal_whisted(None, 0, rng), rng.randrange(4)
    if is_jeu_blanc(hands):
        continue
    trou = detect_trou(hands)
    measured = t.auction(hands, dealer, trou, None, "niveau, au minimum")[1]
    b, log = Bidding(dealer), []
    if trou is not None:
        b.seed_trou(trou, expert_bot.trou_speakers(trou, hands))
    while not b.finished:
        seat = b.turn
        choice = bid_route.route(expert_bot.choose_bid(b, seat, hands[seat]), game_ai.BIDDER.decide(b, seat, hands[seat]), hands[seat], bidding=b)
        choice = expert_bot.parole_rule(b, seat, hands[seat], choice)
        log.append((seat, choice))
        assert expert_bot.apply_choice(b, seat, choice)
    assert log == measured, (hands, dealer, log, measured)
    changed += log != t.auction(hands, dealer, trou, None, None)[1]
assert changed > 40, changed
try:  # reglage coupe : rien ne change
    expert_bot.set_bid_params({"PAROLE_OPEN": False})
    assert expert_bot.parole_rule(b, 0, hands[0], 0) == 0
finally:
    expert_bot.set_bid_params({})
assert expert_bot.PAROLE_OPEN
print("OK : %d encheres changees" % changed)
