"""Tests de agents/expert_bot.py : legalite (jamais une enchere ni une carte
illegale, sur toutes les familles de contrat y compris misere et ecart de
petite misere), absence de triche (la decision ne depend pas des mains
cachees), et regles d'evaluation de main de l'utilisateur.

Lancer : venv/Scripts/python.exe scripts/test_expert_bot.py
"""

import random
import sys

sys.path.insert(0, ".")

from agents import expert_bot
from agents.expert_bot import estimate_tricks, side_suit_tricks, trump_tricks
from engine.bidding import ACTION_WAIT, Bidding, legal_action_ids_with_hand
from engine.cards import deal
from engine.trou import detect_trou

CHECKS = [0]


def check(label, cond):
    CHECKS[0] += 1
    if not cond:
        raise AssertionError("ECHEC : %s" % label)


def card(suit, rank):
    return suit * 13 + rank


def test_hand_evaluation():
    A, K, Q, J = 12, 11, 10, 9
    check("A-R-D annexe = 3 plis (regle utilisateur)", side_suit_tricks([A, K, Q]) == 3)
    check("as sec = 1", side_suit_tricks([A]) == 1)
    check("R-D-V sans as = 2", side_suit_tricks([K, Q, J]) == 2)
    check("R sec = 0", side_suit_tricks([K]) == 0)
    check("atout A-R-D + 3 petits = 6", trump_tricks([A, K, Q, 4, 3, 2]) == 6)
    check("atout A + 4 petits = 3", trump_tricks([A, 5, 4, 3, 2]) == 3)
    check("atout R sec = 0 (non garde)", trump_tricks([K]) == 0)
    hand = [card(0, r) for r in (A, K, Q, 4, 3)] + [card(1, A), card(2, A), card(2, K)] + \
        [card(3, r) for r in (2, 3, 4, 5, 6)]
    check("main de proposition >= 5", estimate_tricks(hand, 0) >= 5)


def random_bidding(rng, hands, dealer):
    bidding = Bidding(dealer)
    trou = detect_trou(hands)
    if trou is not None:
        bidding.seed_trou(trou)
    while not bidding.finished:
        seat = bidding.turn
        bidding.apply(seat, rng.choice(legal_action_ids_with_hand(bidding, seat, hands[seat])))
    return bidding


def test_bot_bidding_always_legal():
    from scripts.expert_bot_match import run_bot_bidding  # leve si illegal
    rng = random.Random(7)
    for _ in range(3000):
        hands = deal(rng)
        run_bot_bidding(hands, rng.randrange(4))
        CHECKS[0] += 1


def test_user_bid_rules_20261027():
    """Profil concurrent joueur_1027 (regles utilisateur du 27/10) : proposer =
    6 plis surs + 2 plis d'honneurs d'atout (R-D-V = 2) ; emballer = 4 plis
    surs (+1 par niveau d'entree) avec 5+ atouts ou 4 dont une figure ; main
    moyenne repartie du premier a parler : attendre. L'ExpertBot ({}) reste
    inchange."""
    from engine.bidding import bid_action_to_dict
    from agents.expert_bot import trump_honour_tricks
    A, K, Q, J = expert_bot.ACE, expert_bot.KING, expert_bot.QUEEN, expert_bot.JACK
    for ranks, want in (([K, Q, J], 2), ([A, K, Q], 3), ([A], 1), ([A, Q, J], 2), ([A, K], 2), ([K, 3], 0),
                        ([Q, J, 5], 0), ([A, J, 4], 1)):
        check("plis d'honneurs %r" % ranks, trump_honour_tricks(ranks) == want)
    expert_bot.set_bid_params(expert_bot.PROFILES["joueur_1027"])
    rng = random.Random(27)
    seen = {"propose": 0, "emballer": 0, "wait": 0}
    for _ in range(3000):
        hands = deal(rng)
        bidding = Bidding(rng.randrange(4))
        trou = detect_trou(hands)
        if trou is not None:
            bidding.seed_trou(trou)
        while not bidding.finished:
            seat = bidding.turn
            choice = expert_bot.apply_bid(bidding, seat, hands[seat])
            if not isinstance(choice, tuple):
                info = bid_action_to_dict(choice)
                kind, hand = info["action"], hands[seat]
                if kind == "propose":
                    check("proposer : 6 plis surs", estimate_tricks(hand, info["suit"]) >= 6)
                    check("proposer : 2 plis d'honneurs",
                          trump_honour_tricks(expert_bot._ranks(hand, info["suit"])) >= 2)
                elif kind == "emballer":
                    check("emballer : 4 plis surs", estimate_tricks(hand, info["suit"]) >= 4)
                    check("emballer : atouts", expert_bot.emballer_suit_ok(hand, info["suit"]))
                elif kind == "wait" and expert_bot.misere_kinds_for(hand) == ():
                    check("attente : main moyenne repartie", expert_bot.balanced_average(hand))
                if kind in seen:
                    seen[kind] += 1
    expert_bot.set_bid_params({})
    check("ExpertBot inchange", expert_bot.PROPOSE_MIN == 3)
    check("regles 27/10 exercees %r" % seen, all(seen.values()))
    print("    annonces vues : %r" % seen)


def test_no_short_emballage_20261030():
    """Signalement 30/10 (bug_table1_1793367748) : emballage ♣ avec le 7♣ seul
    atout. Aucun emballage sans 5 atouts ou 4 dont une figure, ni sans 4 plis
    surs (+1 par niveau d'entree)."""
    from engine.bidding import bid_action_to_dict
    H, D, C, S = 0, 1, 2, 3
    hand = [card(S, r) for r in (1, 2, 3, 0, 6)] + [card(C, 5)] + [card(D, r) for r in (6, 5, 0, 12, 9)] + [
        card(H, 8), card(H, 10)]
    proposer = [card(C, r) for r in (12, 10, 9, 4, 2, 0)] + [card(S, 12), card(S, 9)] + [
        card(H, r) for r in (11, 7, 6, 3)] + [card(D, 8)]
    bidding = Bidding(3)
    bidding.apply(0, ACTION_WAIT)
    propose = [a for a in legal_action_ids_with_hand(bidding, 1, proposer)
               if bid_action_to_dict(a)["action"] == "propose" and bid_action_to_dict(a)["suit"] == C]
    check("proposition ♣ legale", len(propose) == 1 and bidding.apply(1, propose[0]))
    choice = expert_bot.choose_bid(bidding, 2, hand)
    check("main du signalement : pas d'emballage",
          isinstance(choice, tuple) or bid_action_to_dict(choice)["action"] != "emballer")
    rng = random.Random(30)
    seen = 0
    for _ in range(3000):
        hands = deal(rng)
        bidding = Bidding(rng.randrange(4))
        trou = detect_trou(hands)
        if trou is not None:
            bidding.seed_trou(trou)
        while not bidding.finished:
            seat = bidding.turn
            entry = {a: bidding.emballage_entry_level(bid_action_to_dict(a)["suit"])
                     for a in legal_action_ids_with_hand(bidding, seat, hands[seat])
                     if bid_action_to_dict(a)["action"] == "emballer"}
            choice = expert_bot.apply_bid(bidding, seat, hands[seat])
            if not isinstance(choice, tuple) and choice in entry:
                info = bid_action_to_dict(choice)
                seen += 1
                check("emballer : atouts", expert_bot.emballer_suit_ok(hands[seat], info["suit"]))
                # 3 = EMBALLER_MIN depuis 57f1f8b (13e conseil, 12/11 ; 4 avant)
                check("emballer : plis surs", estimate_tricks(hands[seat], info["suit"]) >= 3 + entry[choice] - 8)
    check("emballages exerces %d" % seen, seen > 0)


def test_bot_play_legal_all_families_and_no_cheating():
    from scripts.expert_bot_match import run_bot_bidding
    from scripts.train import build_game, dispatch_play_phase2
    rng = random.Random(11)
    families = set()
    forced = ["petite_misere", "piccolo", "grande_misere", "misere_etalee", "solitaire", "emballage"]
    n = 0
    while n < 1500:
        hands = deal(rng)
        dealer = rng.randrange(4)
        if n % 3 == 2:  # contrat impose, sans enchere (Phase 1) : toutes les miseres
            game, _seats = build_game(forced[(n // 3) % len(forced)], hands, rng, dealer)
            families.add(getattr(game, "kind", None) or game.contract_type)
        else:  # enchere du bot (emballage, solo, trou) ou aleatoire (tout)
            bidding = run_bot_bidding(hands, dealer) if n % 3 == 0 else random_bidding(rng, hands, dealer)
            if bidding.general_pass:
                continue
            contract = bidding.locked_contract
            families.add(contract.get("kind") or contract["type"])
            game = dispatch_play_phase2(contract, hands, dealer, bidding.bid_summary, False)
        while not game.done:
            seat = game.turn
            c = expert_bot.choose_card(game, seat)
            check("carte legale", game.legal_action_mask(seat)[c])
            if rng.random() < 0.1:
                # triche ? redistribuer les cartes cachees des AUTRES sieges
                saved = [list(h) for h in game.hands]
                # (en misere etalee, la main des declarants est PUBLIQUE : pas melangee)
                public = set(game.declarers) if getattr(game, "reveal_declarer_hands", False) else set()
                others = [s for s in range(4) if s != seat and s not in public]
                pool = [x for s in others for x in game.hands[s]]
                rng.shuffle(pool)
                for s in others:
                    k = len(game.hands[s])
                    game.hands[s], pool = pool[:k], pool[k:]
                check("decision independante des mains cachees", expert_bot.choose_card(game, seat) == c)
                game.hands = saved
            game.step(seat, c)
        n += 1
    for fam in ("solo", "emballage", "trou", "petite", "piccolo", "grande", "etalee"):
        check("famille couverte : %s" % fam, fam in families)


def test_hybrid_bidder_legal_and_guarded():
    """Hybride (regles + reseau quelconque) : toujours legal, jamais un solo
    de niveau L avec moins de L-1 plis surs, decisions claires imposees."""
    import torch
    from agents import evolution
    from agents.hybrid_bidder import HybridBidder, bot_choice_as_id, rule_layer
    from engine.bidding import bid_action_to_dict
    torch.manual_seed(3)
    rng = random.Random(5)
    hybrids = [HybridBidder(evolution.new_net()) for _ in range(4)]
    for _ in range(1500):
        hands = deal(rng)
        b = Bidding(rng.randrange(4))
        trou = detect_trou(hands)
        if trou is not None:
            b.seed_trou(trou)
        while not b.finished:
            seat = b.turn
            a = hybrids[seat].decide(b, seat, hands[seat])
            check("hybride legal", a in legal_action_ids_with_hand(b, seat, hands[seat]))
            info = bid_action_to_dict(a)
            if info["action"] in ("solo", "abondance", "solo_chelem"):
                check("garde-fou solo", estimate_tricks(hands[seat], info["suit"]) >= info.get("level", 13) - 1)
            force, permitted = rule_layer(b, seat, hands[seat])
            check("jamais vide", len(permitted) > 0)
            if force is not None:
                check("decision imposee respectee", a == force)
            check("hybride applique", b.apply(seat, a))
    # le coup du bot est toujours representable en id reseau et legal
    rng = random.Random(9)
    for _ in range(1500):
        hands = deal(rng)
        b = Bidding(rng.randrange(4))
        while not b.finished:
            seat = b.turn
            a = bot_choice_as_id(b, seat, expert_bot.choose_bid(b, seat, hands[seat]))
            check("coup du bot legal en id", a in legal_action_ids_with_hand(b, seat, hands[seat]))
            b.apply(seat, a)


def test_team_trump_rules_20261023():
    """Signalement 2026-10-23 : couper en renom quand le partenaire n'est pas
    sur de tenir ; tirer l'atout tant qu'UN adversaire peut couper."""
    from engine.team_trump import TeamTrumpDeal
    spades = 3
    # 1. partenaire (2) entame un petit coeur, siege 3 fournit plus petit, siege 1
    #    (plus tard) peut avoir mieux ; le siege 0 n'a plus de coeur -> il coupe
    hands = [list(range(39, 46)) + list(range(26, 32)), list(range(4, 13)) + list(range(13, 17)),
             [1, 2, 3] + list(range(17, 26)) + [32], [0] + list(range(33, 39)) + list(range(46, 52))]
    g = TeamTrumpDeal(hands, 0, 2, spades, 8, 2, "d", "p", "x")
    g.step(2, 3)
    g.step(3, 0)
    check("renom : coupe si le partenaire n'est pas sur", expert_bot.choose_card(g, 0) // 13 == spades)
    # 2. le siege 1 a montre qu'il n'a plus d'atout, le siege 3 en a encore -> on tire
    hands = [[49, 50, 51] + list(range(0, 10)), [10, 11, 12] + list(range(13, 23)),
             list(range(42, 49)) + [23, 24, 25, 26, 27, 28], [39, 40, 41] + list(range(29, 39))]
    g = TeamTrumpDeal(hands, 0, 2, spades, 8, 0, "d", "p", "x")
    for seat, c in ((0, 51), (1, 13), (2, 42), (3, 39)):
        g.step(seat, c)
    check("atout : tirer tant qu'un adversaire peut couper", expert_bot.choose_card(g, 0) // 13 == spades)


def test_keep_trumps_vs_void_20261030():
    """Demande du 30/10 : adversaires sans atout, on encaisse sa maitresse au
    lieu de faire couper le partenaire en renom."""
    from engine.team_trump import TeamTrumpDeal
    hands = [[51, 12, 0, 1, 25] + list(range(26, 34)), list(range(2, 7)) + list(range(34, 39)) + [20, 21, 22],
             list(range(39, 51)) + [13], list(range(7, 12)) + list(range(14, 20)) + [23, 24]]
    g = TeamTrumpDeal(hands, 0, 2, 3, 8, 0, "d", "p", "x")
    for seat, c in ((0, 51), (1, 34), (2, 39), (3, 14), (0, 12), (1, 2), (2, 13), (3, 7)):
        g.step(seat, c)
    check("renom d'atout : encaisser la maitresse", expert_bot.choose_card(g, 0) == 25)
    expert_bot.set_bid_params({"KEEP_TRUMPS_VS_VOID": False})
    check("sans la regle : couleur du renom du partenaire", expert_bot.choose_card(g, 0) // 13 == 0)
    expert_bot.set_bid_params({})


def test_act1_backs_player_20261122():
    """Miroir de whist-4-it b663bd2 tests/expert_bot_parity_runner.gd _act1_backs_player (decision utilisateur 22/11,
    « 6 petits atouts est un super emballage ») : a l'acte I, la proposition du joueur s'emballe des 3 plis."""
    from engine.bidding import _PROPOSE_BASE, bid_action_to_dict
    from engine.joker_match import bid_params
    H, D, C, S = 0, 1, 2, 3
    six_trumps = [card(H, r) for r in (5, 4, 3, 2, 1, 0)] + [card(C, r) for r in (7, 6, 5)] + [
        card(D, 3), card(D, 2), card(S, 1), card(S, 0)]
    four_small = [card(H, r) for r in (3, 2, 1, 0)] + [card(C, r) for r in (12, 11, 5)] + [
        card(D, r) for r in (12, 2, 1)] + [card(S, r) for r in (12, 1, 0)]

    def backs(params, proposer, hand):
        bidding = Bidding((proposer + 3) % 4)
        check("siege %d propose ♥" % proposer, bidding.apply(proposer, _PROPOSE_BASE + H))
        expert_bot.set_bid_params(params)
        try:
            choice = expert_bot.choose_bid(bidding, proposer + 1, hand)
        finally:
            expert_bot.set_bid_params({})
        return not isinstance(choice, tuple) and bid_action_to_dict(choice)["action"] == "emballer"

    act_1 = bid_params(1, False)
    check("acte I : 6 petits atouts emballent le joueur", backs(act_1, 0, six_trumps))
    check("acte I : pas la proposition d'un bot", not backs(act_1, 1, six_trumps))
    check("acte I : 4 atouts sans figure, personne", not backs(act_1, 0, four_small))
    check("actes II-III : 5 plis comme avant", not backs(bid_params(2, False), 0, six_trumps))
    check("boss de l'acte I aussi", bid_params(1, True) == act_1)
    check("boss suivants : ExpertBot tel quel", bid_params(3, True) == {})
    check("remis a -1 entre deux encheres", expert_bot.PLAYER_PROPOSAL_MIN == -1)
    check("defaut : la main des 6 petits atouts n'emballe pas a 5", not backs(expert_bot.ACT1_BID_PARAMS, 0, six_trumps))
    import inspect
    from engine import joker_match
    check("duel : encheres ExpertBot du jeu ({})", 'match.config.get("kind") == "duel"' in inspect.getsource(joker_match.run_bot_bidding))


def test_trou_overbid_20261226():
    """Annonces au-dessus du Trou retenues par docs/mesures/trou-surenchere-20261226.md, et elles seules."""
    from agents import bid_route
    from engine.bidding import bid_action_to_dict

    def above(hand, is_declarer):
        a = expert_bot.trou_overbid(hand, is_declarer)
        return a if a is None else bid_action_to_dict(a)

    H = 0
    eleven = [card(H, r) for r in (12, 11, 10, 9, 8, 7, 6, 5)] + [card(s, 12) for s in (1, 2)] + [
        card(1, 11), card(2, 2), card(3, 2)]
    twelve = eleven[:-2] + [card(3, 12), card(3, 2)]
    ten = eleven[:-3] + [card(1, 2), card(2, 2), card(3, 2)]
    check("plis estimes 10, 11, 12", [estimate_tricks(h, H) for h in (ten, eleven, twelve)] == [10, 11, 12])
    ab = lambda level: {"action": "abondance", "suit": H, "level": level}
    for is_declarer in (True, False):
        check("10 plis : garder le Trou", above(ten, is_declarer) is None)
        check("11 plis : abondance 10", above(eleven, is_declarer) == ab(10))
    check("12 plis : 11 pour le joueur aux As seulement", (above(twelve, True), above(twelve, False)) == (ab(11), ab(10)))
    low = [card(s, r) for s in range(4) for r in (0, 1, 2)] + [card(0, 3)]
    check("main imprenable : etalee du bouche-trou seulement",
          above(low, False) == {"action": "misere", "kind": "etalee"} and above(low, True) is None)
    check("le routage garde « keep »", bid_route.route(expert_bot.KEEP_TROU, 1, low) == expert_bot.KEEP_TROU)

    rng = random.Random(31)
    trous = 0
    while trous < 400:
        hands = deal(rng)
        trou = detect_trou(hands)
        if trou is None:
            continue
        trous += 1
        b = Bidding(rng.randrange(4))
        asked = (trou["declarer"], trou["partner"])  # tous interroges : garder ou annoncer, toujours legal
        b.seed_trou(trou, asked)
        while not b.finished:
            seat = b.turn
            keep = b.can_keep_trou(seat)
            choice = expert_bot.apply_bid(b, seat, hands[seat])
            if keep:
                want = expert_bot.trou_overbid(hands[seat], seat == trou["declarer"])
                check("Trou garde sauf annonce retenue", choice == (expert_bot.KEEP_TROU if want is None else want))


def test_raise_on_top_20261226():
    """RAISE_ON_TOP : aucune relance ni misere de bot sous le contrat en tete (docs/mesures/relances-20261226.md)."""
    from engine.bidding import bid_action_to_dict
    under = {False: 0, True: 0}
    try:
        for on in (False, True):
            expert_bot.set_bid_params({"RAISE_ON_TOP": on})
            rng = random.Random(17)
            for _ in range(1200):
                hands = deal(rng)
                b = Bidding(rng.randrange(4))
                trou = detect_trou(hands)
                if trou is not None:
                    b.seed_trou(trou)
                while not b.finished:
                    seat = b.turn
                    choice = expert_bot.apply_bid(b, seat, hands[seat])
                    raised = isinstance(choice, tuple) or bid_action_to_dict(choice)["action"] in ("raise", "misere")
                    under[on] += raised and b._is_dominated(b.lie_contract_index[seat])
    finally:
        expert_bot.set_bid_params({})
    check("corrige : aucune sous le contrat en tete", under[True] == 0)
    check("le test voit le defaut sans la correction", under[False] > 0)


def main():
    for t in (test_raise_on_top_20261226, test_trou_overbid_20261226, test_hand_evaluation, test_bot_bidding_always_legal, test_hybrid_bidder_legal_and_guarded, test_user_bid_rules_20261027, test_no_short_emballage_20261030, test_act1_backs_player_20261122,
              test_bot_play_legal_all_families_and_no_cheating, test_team_trump_rules_20261023, test_keep_trumps_vs_void_20261030):
        t()
        print("ok  %s" % t.__name__, flush=True)
    print("%d verifications, toutes OK" % CHECKS[0])


if __name__ == "__main__":
    main()
