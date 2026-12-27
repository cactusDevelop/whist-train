"""Tests du port Python des jokers (engine/jokers.py) contre les regles de
whist-4-it/roguelike/joker_effects.gd + joker_rules.gd.

Usage : venv/Scripts/python.exe scripts/test_jokers.py
"""

import random
import sys

sys.path.insert(0, ".")

from engine import jokers as J
from engine.team_trump import TeamTrumpDeal

H, D, C, S = 0, 1, 2, 3


def card(suit, rank):  # rank : 2..14 (As = 14)
    return suit * 13 + rank - 2


def setup(trump=S, partner_of=(2, 3, 0, 1)):
    state = J.MatchState([[], [], [], []], random.Random(0))
    rules = J.JokerRules(state)
    hands = [[card(s, r) for s in range(4) for r in range(2 + i * 3, 2 + i * 3 + 3)] + [card(H, 14 - i)]
             for i in range(4)]
    game = TeamTrumpDeal([sorted(h) for h in hands], 0, 2, trump, 8, 0, "emballage", "emballage", "defenseur")
    contract = {"type": "emballage", "declarer": 0, "partner": 2, "suit": trump, "level": 8}
    rules.new_hand(game, contract)
    return state, rules, game


def check(name, got, want):
    ok = got == want
    print("%s %s : %r%s" % ("OK " if ok else "KO ", name, got, "" if ok else " (attendu %r)" % (want,)))
    return ok


def main():
    oks = []
    # Embuscade (siege 1) : la coupe d'un adversaire (siege 0) ne gagne pas.
    state, rules, game = setup()
    rules.effects.append(J.make_effect("embuscade", 1))
    plays = [(1, card(H, 5)), (2, card(H, 9)), (3, card(H, 3)), (0, card(S, 2))]
    oks.append(check("embuscade bloque la coupe adverse", rules.trick_winner(plays, H, S), 2))
    rules.on_trick_resolved(2, plays)
    oks.append(check("embuscade depensee apres usage", rules.effects, []))
    # ... mais pas la coupe du partenaire de contrat (siege 2 = partner_of[0]).
    state, rules, game = setup()
    rules.effects.append(J.make_effect("embuscade", 0))
    plays = [(1, card(H, 5)), (3, card(H, 9)), (0, card(H, 3)), (2, card(S, 2))]
    oks.append(check("embuscade laisse couper le partenaire", rules.trick_winner(plays, H, S), 2))
    # Camps tires du contrat (whist-4-it a3d70cf) : les defenseurs sont allies.
    state, rules, game = setup()
    rules.effects.append(J.make_effect("embuscade", 1))
    plays = [(0, card(H, 5)), (1, card(H, 9)), (2, card(H, 3)), (3, card(S, 2))]
    oks.append(check("defenseurs : embuscade laisse couper l'autre defenseur", rules.trick_winner(plays, H, S), 3))
    rules.bind(game, {"type": "misere", "kind": "grande", "declarers": [1, 3]})
    oks.append(check("misere : deux declarants adversaires", rules.is_opponent(1, 3), True))
    oks.append(check("misere : defenseurs allies", rules.is_opponent(0, 2), False))
    rules.bind(game, {"type": "solo", "suit": S, "level": 6, "declarer": 1})
    oks.append(check("solo : defenseurs allies", (rules.is_opponent(0, 2), rules.is_opponent(0, 1)), (False, True)))
    rules.bind(game, None)
    oks.append(check("sans contrat : tous adversaires", rules.is_opponent(0, 2), True))
    # Coup de Vent : pas d'atout pour ce pli.
    state, rules, game = setup()
    rules.effects.append(J.make_effect("coup_de_vent", 1))
    oks.append(check("coup de vent : atout du pli", rules.trick_trump(), None))
    plays = [(0, card(H, 5)), (1, card(H, 9)), (2, card(H, 3)), (3, card(S, 14))]
    oks.append(check("coup de vent : la coupe ne gagne plus", rules.trick_winner(plays, H, None), 1))
    rules.on_trick_resolved(1, plays)
    oks.append(check("coup de vent : portee du pli", rules.effects, []))
    # Kermesse : pli gagne par une figure = 2, par un As = 1.
    state, rules, game = setup()
    rules.effects.append(J.make_effect("kermesse", 1))
    oks.append(check("kermesse figure", rules.trick_value(1, [(1, card(H, 13))]), 2))
    oks.append(check("kermesse as", rules.trick_value(1, [(1, card(H, 14))]), 1))
    rules.effects.append(J.make_effect("kermesse", 3))
    oks.append(check("deux kermesses s'empilent", rules.trick_value(1, [(1, card(H, 12))]), 3))
    # Voeu de pauvrete (043f) : un joker pioche tous les 3 plis perdus.
    state, rules, game = setup()
    state.draw_pile[1] = ["main_lourde", "embuscade"]
    rules.effects.append(J.make_effect("voeu_de_pauvrete", 1))
    for w in (0, 1, 2):
        rules.on_trick_resolved(w, [])
    oks.append(check("voeu : 2 plis perdus, rien", state.joker_hand[1], []))
    rules.on_trick_resolved(3, [])
    oks.append(check("voeu : 3e pli perdu, une pioche", (len(state.joker_hand[1]), state.energy[1]), (1, 0)))
    # Kermesse (043f) : plis du camp du proprietaire seulement.
    state, rules, game = setup()
    rules.effects.append(J.make_effect("kermesse", 1))
    oks.append(check("kermesse : figure adverse, rien", rules.trick_value(0, [(0, card(H, 13))]), 1))
    # Economie : pioche, cout, passif arme a la pioche, defausse recyclee.
    state = J.MatchState([[], ["kermesse", "voeu_de_pauvrete", "main_lourde"], [], []], random.Random(1))
    rules = J.JokerRules(state)
    state.start_hand()
    oks.append(check("pioche 3 / energie 3", (len(state.joker_hand[1]), state.energy[1]), (3, 3)))
    oks.append(check("passif arme a la pioche", [e.id for e in rules.effects], ["voeu_de_pauvrete"]))
    oks.append(check("passif non jouable", state.play_error(1, "voeu_de_pauvrete"), "passive"))
    state.energy[1] = 1
    oks.append(check("energie insuffisante", state.play_error(1, "kermesse"), "energy"))
    state.end_hand()
    state.draw_jokers(1, 2)
    oks.append(check("defausse remelangee dans la pioche", len(state.joker_hand[1]) + len(state.draw_pile[1]), 3))
    # JokerHand : la valeur du pli et le meneur suivant passent dans le moteur.
    state, rules, game = setup(trump=S)
    hand = J.JokerHand(game, {"type": "emballage", "declarer": 0, "partner": 2, "suit": S, "level": 8}, state, rules)
    rules.effects.append(J.make_effect("kermesse", 1))
    hand.step(0, card(H, 2))
    hand.step(1, card(H, 13) if card(H, 13) in game.hands[1] else game.hands[1][0])
    hand.step(2, game.hands[2][0])
    hand.step(3, game.hands[3][0])
    oks.append(check("tricks_won total = valeur du pli", sum(game.tricks_won) in (1, 2), True))
    oks.append(check("le gagnant mene", game.turn, [s for s in range(4) if game.tricks_won[s]][0]))
    oks += v2_tests()
    oks += jokers_joues_tests()
    print("%d/%d" % (sum(oks), len(oks)))
    sys.exit(0 if all(oks) else 1)


def v2_tests():
    """Catalogue complet (v2, 2026-10-13) contre joker_effects.gd."""
    oks = []
    contract = {"type": "emballage", "declarer": 0, "partner": 2, "suit": S, "level": 8}

    def trick_with(jid, owner, plays, trump=S):
        state, rules, game = setup(trump=trump)
        e = J.make_effect(jid, owner)
        rules.effects.append(e)
        if isinstance(e, J.TrickJoker):
            rules.joker_cards[owner] = jid
        return rules.trick_winner(plays, suit_of_card(plays[0][1]), rules.trick_trump()), rules

    def suit_of_card(c):
        return c // 13

    # Cartes de pli (le joueur 0 et son partenaire 2 contre 1 et 3).
    # 6c54 : le Cameleon vaut un Valet (une Dame avant)
    oks.append(check("cameleon : vaut un Valet", J.make_effect("cameleon", 0).make_card(H, None), card(H, 11)))
    w, _ = trick_with("cameleon", 0, [(1, card(H, 9)), (2, card(H, 3)), (3, card(H, 10)), (0, card(H, 11))])
    oks.append(check("cameleon : le Valet bat le 10", w, 0))
    # 592e (whist-4-it 8a6f635) : egalite joker / vraie carte -> la vraie carte gagne, entre deux jokers le premier.
    w, _ = trick_with("cameleon", 0, [(1, card(H, 11)), (2, card(H, 3)), (3, card(H, 10)), (0, card(H, 11))])
    oks.append(check("cameleon : perd l'egalite face au vrai Valet pose avant", w, 1))
    w, _ = trick_with("cameleon", 0, [(0, card(H, 11)), (1, card(H, 11)), (2, card(H, 3)), (3, card(H, 10))])
    oks.append(check("cameleon : perd l'egalite face au vrai Valet pose apres", w, 1))
    w, rules = trick_with("cameleon", 0, [(0, card(H, 11)), (1, card(H, 9)), (2, card(H, 11)), (3, card(H, 10))])
    oks.append(check("cameleon : vrai Valet du partenaire", w, 2))
    state, rules, game = setup(trump=S)
    rules.effects += [J.make_effect("cameleon", 0), J.make_effect("cameleon", 1)]
    rules.joker_cards.update({0: "cameleon", 1: "cameleon"})
    w = rules.trick_winner([(0, card(H, 11)), (1, card(H, 11)), (2, card(H, 3)), (3, card(H, 10))], H, rules.trick_trump())
    oks.append(check("deux jokers a egalite : le premier pose garde le pli", w, 0))
    w, _ = trick_with("cameleon", 0, [(1, card(H, 11)), (2, card(H, 3)), (3, card(D, 11)), (0, card(H, 11))])
    oks.append(check("cameleon : pas d'egalite avec une autre couleur", w, 1))
    w, _ = trick_with("zero", 0, [(1, card(H, 9)), (2, card(H, 3)), (3, card(H, 4)), (0, card(H, 2))])
    oks.append(check("zero : ne gagne jamais", w, 1))
    w, _ = trick_with("traitre", 0, [(1, card(H, 9)), (2, card(H, 3)), (3, card(H, 4)), (0, card(H, 2))])
    oks.append(check("traitre : la plus faible (hors traitre) gagne", w, 2))
    w, _ = trick_with("borgne", 0, [(1, card(H, 9)), (2, card(H, 3)), (3, card(S, 4)), (0, card(H, 14))])
    oks.append(check("borgne : perd si quelqu'un coupe", w, 3))
    w, _ = trick_with("borgne", 0, [(1, card(H, 9)), (2, card(H, 3)), (3, card(H, 4)), (0, card(H, 14))])
    oks.append(check("borgne : As sans coupe", w, 0))
    w, rules = trick_with("collet", 0, [(1, card(H, 9)), (2, card(H, 3)), (3, card(H, 4)), (0, card(H, 14))])
    oks.append(check("collet (6c54) : ma prochaine carte ne gagne pas", w, 1))
    rules.on_trick_resolved(1, [(1, card(H, 9)), (2, card(H, 3)), (3, card(H, 4)), (0, card(H, 14))])
    oks.append(check("collet : une seule carte", rules.effects, []))
    _, rules = trick_with("carte_fantome", 0, [(1, card(H, 9)), (2, card(H, 3)), (3, card(H, 4)), (0, card(H, 2))])
    oks.append(check("carte fantome : pli a 0", rules.trick_value(1, [(1, card(H, 9))]), 0))
    _, rules = trick_with("double_valet", 0, [(1, card(H, 9)), (0, card(H, 11))])
    oks.append(check("double valet : pli a 2 pour son proprietaire", rules.trick_value(0, [(0, card(H, 11))]), 2))
    w, _ = trick_with("inversion", 1, [(1, card(H, 9)), (2, card(H, 3)), (3, card(S, 4)), (0, card(H, 2))])
    oks.append(check("inversion (0e9a) : une coupe -> le plus faible atout", w, 3))
    w, _ = trick_with("inversion", 1, [(1, card(H, 9)), (2, card(S, 3)), (3, card(S, 4)), (0, card(H, 2))])
    oks.append(check("inversion (0e9a) : deux coupes -> le plus petit atout", w, 2))
    w, _ = trick_with("inversion", 1, [(1, card(H, 9)), (2, card(H, 3)), (3, card(C, 4)), (0, card(H, 2))])
    oks.append(check("inversion : sans coupe, la plus faible de la couleur demandee", w, 0))
    # JokerHand.step_joker_card : la main ne diminue pas, le pli se resout.
    state, rules, game = setup(trump=S)
    hand = J.JokerHand(game, contract, state, rules)
    game.turn = 1
    hand.step(1, card(H, 5))
    hand.step(2, card(H, 8))
    hand.step(3, card(H, 11))
    before = list(game.hands[0])
    rules.effects.append(J.make_effect("cameleon", 0))
    hand.step_joker_card(0, card(H, 11), "cameleon")
    oks.append(check("carte de joker : main intacte", game.hands[0], before))
    oks.append(check("carte de joker : pli resolu, le vrai Valet garde l'egalite",
                     (game.trick_count, game.tricks_won[3], game.turn), (1, 1, 3)))
    # Sorts et pieges.
    state, rules, game = setup()
    rules.effects.append(J.make_effect("fausse_piste", 0))
    oks.append(check("fausse piste : sort adverse annule", rules.play(1, "coup_de_vent"), {"cancelled": True}))
    oks.append(check("fausse piste : une seule fois", rules.play(3, "coup_de_vent"), {}))
    state, rules, game = setup()
    rules.effects.append(J.make_effect("fausse_piste", 0))
    oks.append(check("fausse piste (6c54) : une aura adverse aussi", rules.play(1, "kermesse"), {"cancelled": True}))
    state, rules, game = setup()
    rules.effects.append(J.make_effect("silence_du_cercle", 0))
    oks.append(check("silence : aucun joker adverse, aura comprise",
                     [rules.play(1, "coup_de_vent"), rules.play(1, "kermesse")], [{"error": "silence"}] * 2))
    oks.append(check("silence : le proprietaire et son partenaire jouent",
                     [rules.blocked("main_lourde", 0), rules.blocked("main_lourde", 2)], [False, False]))
    for _ in range(5):
        rules.on_trick_resolved(0, [])
    oks.append(check("silence : toute la donne (043f)", rules.blocked("coup_de_vent", 1), True))
    state, rules, game = setup(trump=H)
    rules.effects.append(J.make_effect("lune_noire", 0))
    oks.append(check("lune noire (dcf1) : atout coeur -> pique", rules.trick_trump(), S))
    plays = [(0, card(C, 5)), (1, card(H, 9)), (2, card(S, 3)), (3, card(C, 9))]
    oks.append(check("lune noire : un coeur coupe comme un pique, le plus haut gagne", rules.trick_winner(plays, C, S), 1))
    plays = [(0, card(H, 9)), (1, card(S, 9)), (2, card(H, 2)), (3, card(C, 9))]
    oks.append(check("lune noire : entre jumelles la vraie noire gagne", rules.trick_winner(plays, H, S), 1))
    plays = [(0, card(H, 10)), (1, card(S, 9)), (2, card(H, 2)), (3, card(C, 9))]
    oks.append(check("lune noire : fausse plus haute bat vraie plus basse", rules.trick_winner(plays, H, S), 0))
    oks.append(check("lune noire : fournir un pique avec un coeur",
                     rules.legal_cards([card(H, 5), card(C, 5)], S, 0), [card(H, 5)]))
    state, rules, game = setup(trump=S)
    state.joker_hand[0] = ["lune_noire"]
    state.energy[0] = 3
    oks.append(check("lune noire (dcf1) : plus de pointless", state.play_error(0, "lune_noire"), ""))
    rules.effects.append(J.make_effect("lune_noire", 0))
    rules.effects.append(J.make_effect("coeur_de_zinneke", 0))
    plays = [(0, card(H, 14)), (1, card(H, 2)), (2, card(H, 3)), (3, card(H, 4))]
    rules.on_trick_resolved(0, plays)
    oks.append(check("coeur de zinneke : lit la couleur transformee", rules.score_bonus[0], 0))
    state, rules, game = setup(trump=S)
    oks.append(check("brouillard (6c54) : cible une couleur", rules.play(0, "brouillard_de_la_senne"), {"error": "target"}))
    rules.play(0, "brouillard_de_la_senne", C)
    game.turn = 0
    oks.append(check("brouillard : atout choisi quand le proprietaire entame", rules.trick_trump(), C))
    game.turn = 1
    oks.append(check("brouillard : atout du contrat quand un autre entame", rules.trick_trump(), S))
    state, rules, game = setup()
    rules.effects.append(J.make_effect("gueule_de_bois", 0))
    oks.append(check("gueule de bois (6c54) : l'adversaire joue sa plus forte",
                     rules.bot_card(1, card(H, 5), [card(H, 5), card(H, 14), card(H, 9)]), card(H, 14)))
    oks.append(check("gueule de bois : pas le partenaire",
                     rules.bot_card(2, card(H, 14), [card(H, 14), card(H, 5)]), card(H, 14)))
    state, rules, game = setup()
    oks.append(check("dette : cible adverse seulement", rules.play(0, "dette_de_jeu", 2), {"error": "target"}))
    rules.play(0, "dette_de_jeu", 1)
    rules.on_trick_resolved(1, [])
    oks.append(check("dette : 5 points cedes", rules.score_bonus, [5, -5, 0, 0]))
    state, rules, game = setup()
    oks.append(check("hamecon : cible obligatoire", rules.play(0, "remonte_pli"), {"error": "target"}))
    oks.append(check("hamecon : pas soi-meme", rules.play(0, "remonte_pli", 0), {"error": "target"}))
    game.hands[0][:] = [card(S, 2), card(S, 14)]
    game.hands[1][:] = [card(H, 9)]
    got = rules.play(0, "remonte_pli", 1)
    oks.append(check("hamecon : carte volee contre ma plus faible",
                     (got, sorted(game.hands[0]), game.hands[1]),
                     ({"hooked": card(H, 9)}, sorted([card(S, 14), card(H, 9)]), [card(S, 2)])))
    game.hands[1][:] = []
    oks.append(check("hamecon : main vide", rules.play(0, "remonte_pli", 1), {"error": "none"}))
    state, rules, game = setup()
    state.joker_hand[0] = ["la_peche"]
    state.energy[0] = 3
    oks.append(check("la peche : pointless sans defausse", state.play_error(0, "la_peche"), "pointless"))
    state.discard[0] = ["kermesse", "inversion"]
    oks.append(check("la peche : jouable", state.play_error(0, "la_peche"), ""))
    rules.play(0, "la_peche")
    oks.append(check("la peche : le dernier joker revient", (state.joker_hand[0], state.discard[0]),
                     (["la_peche", "inversion"], ["kermesse"])))
    oks.append(check("la peche : les bots ne la jouent pas", "la_peche" in J.CASTABLE or "remonte_pli" in J.CASTABLE, False))
    state, rules, game = setup()
    game.trick_count = 4
    oks.append(check("horloge (8f41) : pas avant le 6e pli", rules.play(0, "horloge_arretee"), {"error": "early"}))
    oks.append(check("horloge (8f41) : masquee avant le 6e pli", J.make_effect("horloge_arretee", 0).pointless(rules), True))
    game.trick_count = 5
    game.tricks_won[:] = [3, 1, 1, 0]
    oks.append(check("horloge (8f41) : jouable au 6e pli", J.make_effect("horloge_arretee", 0).pointless(rules), False))
    rules.play(0, "horloge_arretee")
    oks.append(check("horloge : la donne s'arrete apres ce pli", rules.hand_tricks(), 6))
    game.trick_count = 6
    game.tricks_won[:] = [4, 1, 1, 0]
    rules.on_trick_resolved(0, [])
    oks.append(check("horloge : les 7 plis restants au camp en tete", game.tricks_won, [11, 1, 1, 0]))
    state, rules, game = setup()
    game.trick_count = 5
    game.hands[0] = game.hands[0][:8]
    rules.play(0, "horloge_arretee")
    oks.append(check("courant d'air (e1f4) : refuse sous Horloge, plis classiques", rules.play(0, "courant_d_air"), {"error": "hand"}))
    state, rules, game = setup()
    game.trick_count = 7
    game.tricks_won[:] = [4, 3, 0, 0]
    rules.play(1, "horloge_arretee")
    game.trick_count = 8
    game.tricks_won[:] = [4, 4, 0, 0]
    rules.on_trick_resolved(1, [])
    oks.append(check("horloge : egalite, personne", game.tricks_won, [4, 4, 0, 0]))
    # Enchere et ecarts.
    state, rules, game = setup()
    c = {"type": "solo", "suit": S, "level": 6, "declarer": 1}
    rules.bind(game, c)
    game.trump_suit = S
    fer = J.make_effect("main_de_fer", 0)
    oks.append(check("main de fer (8261) : sort de 3 sur un contrat adverse",
                     (J.jtype("main_de_fer"), J.jcost("main_de_fer"), J.jsuspicion("main_de_fer"), fer.pointless(rules)),
                     ("sort", 3, 4, False)))  # 8ebd : Legendaire -> soupcon 4
    oks.append(check("main de fer : sans couleur ou la meme, refuse", (rules.play(0, "main_de_fer"), rules.play(0, "main_de_fer", S)),
                     ({"error": "target"}, {"error": "target"})))
    oks.append(check("main de fer : atout change", (rules.play(0, "main_de_fer", H), c["suit"], game.trump_suit), ({}, H, H)))
    rules.bind(game, {"type": "emballage", "suit": S, "level": 8, "declarer": 2, "partner": 0})
    oks.append(check("main de fer : inutile dans son camp", fer.pointless(rules), True))
    rules.bind(game, {"type": "misere", "kind": "petite", "declarers": [1]})
    oks.append(check("main de fer : inutile sans atout", fer.pointless(rules), True))
    rules.bind(game, c)
    game.current_trick = [(1, card(H, 2))]
    oks.append(check("main de fer : inutile une carte posee", fer.pointless(rules), True))
    game.current_trick = []
    game.trick_count = 1
    oks.append(check("main de fer : inutile apres le premier pli", fer.pointless(rules), True))
    state, rules, game = setup()
    rules.bind(game, {"type": "misere", "kind": "petite", "declarers": [0]})
    rules.play(0, "pot_de_vin")
    oks.append(check("pot-de-vin (6c54) : 1er pli de sa misere a 0, puis 1",
                     [rules.trick_value(0, [(0, card(H, 2))]), rules.trick_value(0, [(0, card(H, 3))])], [0, 1]))
    state, rules, game = setup()
    rules.trick_winners = [0]
    game.tricks_won[0] = 1
    oks.append(check("pli refile (6c54) : vers un adversaire seulement", rules.play(0, "pli_refile", 2), {"error": "target"}))
    oks.append(check("pli refile : mon dernier pli passe", (rules.play(0, "pli_refile", 1), game.tricks_won[:2]),
                     ({"to": 1}, [0, 1])))
    state, rules, game = setup()
    game.trick_count = 1
    oks.append(check("courant d'air (6c54) : la plus forte", rules.play(0, "courant_d_air"), {"discarded": card(H, 14)}))
    rules.effects = [J.make_effect("valet_borgne", 0)]
    oks.append(check("valet borgne (8f41) : ses points perdus deviennent gagnes", rules.adjust_deltas([-7, 3, -3, 1], {}), [7, 3, -3, 1]))
    oks.append(check("6c54 : zinneke +3, treizieme 4 plis, couts inversion / chapeau",
                     (J.CoeurDeZinneke.BONUS, J.TreiziemeCarte.LAST, J.jcost("inversion"), J.jcost("coup_du_chapeau")),
                     (3, 4, 3, 1)))  # 8ebd : Inversion 3
    # Main Lourde (6c54) : pioche 2, puis defausse 1 (bot : un joker qu'il ne lance jamais d'abord).
    state = J.MatchState([[], [], [], []], random.Random(0))
    rules = J.JokerRules(state)
    state.joker_hand[1] = ["main_lourde"]
    state.draw_pile[1] = ["kermesse", "courant_d_air"]
    state.energy[1] = 3
    J.spend(state, 1, "main_lourde", rules.play(1, "main_lourde"))
    oks.append(check("main lourde : pioche 2, le bot defausse le non lancable",
                     (state.joker_hand[1], state.discard[1], state.to_discard[1]),
                     (["kermesse"], ["main_lourde", "courant_d_air"], 0)))
    state.joker_hand[0] = ["main_lourde"]
    state.draw_pile[0] = ["zero", "miroir"]
    J.spend(state, 0, "main_lourde", rules.play(0, "main_lourde"))
    oks.append(check("main lourde : le joueur defausse le plus recent", state.joker_hand[0], ["miroir"]))
    c = {"type": "solo", "suit": S, "level": 6, "declarer": 0}
    rules.effects = [J.make_effect("bluff", 0)]
    oks.append(check("bluff : demi-perte (vers 0)", rules.adjust_deltas([-7, 3, 3, 1], c), [-3, 3, 3, 1]))
    rules.effects = []
    rules.curses = [J.make_effect("pacte_du_tenancier", 0)]
    oks.append(check("pacte : -5 par contrat rate (043f)", rules.adjust_deltas([-7, 3, 3, 1], c), [-12, 3, 3, 1]))
    # Economie du joueur : amelioration, maudits, Soupcon, Oeil.
    oks.append(check("amelioration : cout -1", (J.jcost("inversion+"), J.known("zero+")), (2, True)))  # 8ebd : Inversion 3, Zero coute 1 -> ameliorable
    state = J.MatchState([["cartes_marquees", "regard_furtif", "livre_de_comptes"], [], [], []], random.Random(2), 9)
    rules = J.JokerRules(state)
    state.arm_curses()
    oks.append(check("maudit arme, jamais pioche", (state.curses[0], len(state.draw_pile[0])), (["cartes_marquees"], 2)))
    oks.append(check("cartes marquees : sorts a 0", rules.cost_of(0, "regard_furtif"), 0))
    state.joker_hand[0] = ["regard_furtif"]
    state.spend(0, "regard_furtif")
    oks.append(check("soupcon : +2 (arriere-salle), plafonne", state.suspicion, 10))
    J.watch_eye(state, rules, "points", "regard_furtif")
    oks.append(check("oeil : sanction points et jauge videe", (rules.score_bonus[0], state.suspicion), (-20, 0)))
    oks += review_20261014_tests()
    oks += dominion_tests()
    oks += balance_55e9_tests()
    oks += balance_3fed_tests()
    oks += balance_1886_tests()
    oks += skill_cc0e_tests()
    oks += skill_d6eb_tests()
    return oks


def dominion_tests():
    """a76f : les 12 jokers recycles a la Dominion, memes cas et memes attendus que
    whist-4-it/tests/dominion_jokers_runner.gd (lots A et B, Complice, Feu de Paille, ids)."""
    from agents import joker_expert as X
    oks = []

    def st(jokers, pile=()):
        state, rules, game = setup()
        state.draw_pile[0] = list(pile)
        state.energy = [3, 3, 3, 3]
        state.joker_hand[0] = list(jokers)
        return state

    def cast(state, jid, target=-1, seat=0):
        err = state.play_error(seat, jid)
        if err:
            return {"error": err}
        played = state.rules.play(seat, jid, target)
        if not played.get("error"):
            state.spend(seat, jid)
        return played

    s = st(["ardoise2"], ["zero", "miroir", "embuscade"])
    cast(s, "ardoise2")
    oks.append(check("ardoise2 : 2 pioches, 1 du", [s.joker_hand[0], s.debts[0], s.energy[0]], [["embuscade", "miroir"], 1, 3]))
    s = st(["tournee_generale2"], ["zero", "miroir", "embuscade", "kermesse"])
    for seat in (1, 2, 3):
        s.draw_pile[seat] = ["zero", "miroir"]
    cast(s, "tournee_generale2")
    oks.append(check("tournee generale2 : 3 pour lui, 1 par adversaire, rien au partenaire",
                     [len(h) for h in s.joker_hand] + [s.energy[0]], [3, 1, 0, 1, 2]))
    s = st(["valet_de_chambre2"], ["cameleon", "zero", "valet_de_chambre2", "miroir"])
    cast(s, "valet_de_chambre2")
    oks.append(check("valet de chambre2 : le prochain Valet, jamais un autre Valet de Chambre",
                     [s.joker_hand[0], s.draw_pile[0]], [["cameleon"], ["zero", "valet_de_chambre2", "miroir"]]))
    s = st(["valet_de_chambre2"], ["zero", "miroir"])
    oks.append(check("valet de chambre2 : sans Valet", s.play_error(0, "valet_de_chambre2"), "no_valet"))
    s = st(["addition2"], ["zero", "miroir"])
    cast(s, "addition2")
    oks.append(check("addition2 : +1 pour 1, un joker, un sou", [s.energy[0], s.joker_hand[0], s.sous_won], [3, ["miroir"], 1]))
    s = st(["vieille_habitude2", "zero"], ["miroir"] * 5)
    cast(s, "vieille_habitude2")
    oks.append(check("vieille habitude2 : jusqu'a 4 en main", len(s.joker_hand[0]), 4))
    s = st(["vieille_habitude2", "zero", "zero", "miroir", "miroir"], ["kermesse"])
    oks.append(check("vieille habitude2 : deja 4", s.play_error(0, "vieille_habitude2"), "full"))
    s = st(["chope_vide3"], ["zero"])
    cast(s, "chope_vide3")
    oks.append(check("chope vide3 : un joker et +2 pour 1", [s.joker_hand[0], s.energy[0]], [["zero"], 4]))
    s = st(["mauvais_perdant2"])
    s.joker_hand[1], s.joker_hand[2], s.joker_hand[3] = ["zero", "kermesse"], ["embuscade"], ["miroir"]
    cast(s, "mauvais_perdant2")
    oks.append(check("mauvais perdant2 : chaque adversaire bot en jette un, pas le partenaire",
                     [s.joker_hand[1], s.joker_hand[2], s.joker_hand[3], s.discard[1]], [["kermesse"], ["embuscade"], [], ["zero"]]))
    s = st(["mauvais_perdant2"])
    oks.append(check("mauvais perdant2 : personne n'a de joker", s.play_error(0, "mauvais_perdant2"), "no_joker"))

    s = st(["complice2", "kermesse", "chope_vide3"], ["zero", "miroir", "embuscade"])
    s.energy[0] = 4
    cast(s, "complice2")
    cast(s, "kermesse")
    oks.append(check("complice2 : une aura n'est pas un sort, il attend", any(isinstance(e, J.Complice2) for e in s.rules.effects), True))
    played = cast(s, "chope_vide3")
    oks.append(check("complice2 : le sort suivant agit deux fois", [played.get("twice", False), len(s.joker_hand[0]), s.energy[0]], [True, 2, 4]))
    oks.append(check("complice2 : puis il part", any(isinstance(e, J.Complice2) for e in s.rules.effects), False))
    s = st(["complice2", "main_lourde"], ["zero", "miroir", "embuscade", "kermesse"])
    cast(s, "complice2")
    played = cast(s, "main_lourde")
    oks.append(check("complice2 : Main Lourde deux fois, 4 pioches, 2 dues", [len(s.joker_hand[0]), played.get("discard", 0)], [4, 2]))
    oks.append(check("complice2 : jamais un sort qui dure la donne", J.Complice2("complice2", 0).doubles(0, "horloge_arretee"), False))

    s = st(["consigne2", "zero", "miroir", "embuscade"], ["kermesse", "coup_de_vent"])
    cast(s, "consigne2")
    oks.append(check("consigne2 : les autres jokers proposes", [s.choices[0].get("kind"), s.choices[0].get("options")], ["consigne", ["zero", "miroir", "embuscade"]]))
    oks.append(check("consigne2 : la main attend le choix", s.play_error(0, "zero"), "choice"))
    oks.append(check("consigne2 : choix hors bornes refuses", [s.choose(0, [5]), s.choose(0, [0, 0])], ["picks", "picks"]))
    oks.append(check("consigne2 : deux jetes, deux pioches, sans energie",
                     [s.choose(0, [0, 2]), s.joker_hand[0], s.discard[0], s.energy[0], s.choices[0]],
                     ["", ["miroir", "coup_de_vent", "kermesse"], ["consigne2", "zero", "embuscade"], 3, {}]))
    s = st(["consigne2", "zero"])
    cast(s, "consigne2")
    oks.append(check("consigne2 : n'en jeter aucun est un choix", [s.choose(0, []), s.joker_hand[0]], ["", ["zero"]]))
    s = st(["consigne2"])
    oks.append(check("consigne2 : seule en main", s.play_error(0, "consigne2"), "empty_hand"))

    s = st(["cendrier2"], ["zero"])
    s.discard[0] = ["kermesse", "miroir"]
    cast(s, "cendrier2")
    oks.append(check("cendrier2 : pioche, puis la defausse proposee (sans lui)",
                     [s.joker_hand[0], s.choices[0].get("options"), s.choices[0].get("min")], [["zero"], ["kermesse", "miroir"], 1]))
    oks.append(check("cendrier2 : un a choisir", s.choose(0, []), "picks"))
    s.choose(0, [0])
    oks.append(check("cendrier2 : sur le dessus de la pioche", [s.draw_pile[0], s.discard[0]], [["kermesse"], ["miroir", "cendrier2"]]))

    s = st(["poche_interieure2"], ["zero", "miroir", "embuscade", "kermesse"])
    cast(s, "poche_interieure2")
    oks.append(check("poche interieure2 : les 3 prochains, le dessus d'abord",
                     [s.choices[0].get("options"), s.choices[0].get("ordered")], [["kermesse", "embuscade", "miroir"], True]))
    s.choose(0, [2, 0])
    oks.append(check("poche interieure2 : gardes dans l'ordre choisi, l'autre jete",
                     [s.draw_pile[0], s.discard[0]], [["zero", "kermesse", "miroir"], ["poche_interieure2", "embuscade"]]))
    s = st(["poche_interieure2"], ["zero", "bluff", "miroir"])
    cast(s, "poche_interieure2")
    s.end_hand()
    oks.append(check("fin de donne : un joueur garde ses jokers de pli, une enchere est passee",
                     [s.choices[0], s.draw_pile[0], "bluff" in s.discard[0]], [{}, ["zero", "miroir"], True]))
    s = st(["cendrier2"], ["zero"])
    s.players = []
    s.discard[0] = ["miroir", "kermesse"]
    cast(s, "cendrier2")
    oks.append(check("cendrier2 d'un bot : choisit aussitot le sort qu'il lance", [s.choices[0], s.draw_pile[0]], [{}, ["kermesse"]]))

    s = st(["feu_de_paille2"], ["zero", "chope_vide3"])
    cast(s, "feu_de_paille2")
    oks.append(check("feu de paille2 : un sort au dessus est lance gratuitement",
                     [s.energy[0], s.joker_hand[0], s.discard[0]], [5, ["zero"], ["chope_vide3", "feu_de_paille2"]]))
    s = st(["feu_de_paille2"], ["zero", "kermesse"])
    cast(s, "feu_de_paille2")
    oks.append(check("feu de paille2 : le reste est seulement jete", [s.discard[0], len(s.rules.effects)], [["kermesse", "feu_de_paille2"], 0]))
    s = st(["feu_de_paille2"], ["zero", "remonte_pli"])
    cast(s, "feu_de_paille2")
    oks.append(check("feu de paille2 : un sort a cible en demande une, adversaires d'abord",
                     [s.choices[0].get("kind"), s.choices[0].get("options", [None])[0], s.choices[0].get("joker")], ["target", 1, "remonte_pli"]))
    s.choose(0, [0])
    oks.append(check("feu de paille2 : puis il la vise (gratuit)", ["remonte_pli" in s.cast_ids[0], s.energy[0]], [True, 3]))
    s = st(["feu_de_paille2"])
    oks.append(check("feu de paille2 : rien a reveler", s.play_error(0, "feu_de_paille2"), "pile"))
    for seat in (0, 1):  # fc90 : joueur et bot, la defausse due part avec Feu de Paille2 deja paye
        s = st([], [])
        s.players = [0]
        s.joker_hand[seat] = ["feu_de_paille2", "kermesse"]
        s.draw_pile[seat] = ["zero", "miroir", "embuscade", "main_lourde"]
        played = s.rules.play(seat, "feu_de_paille2")
        oks.append(check("feu de paille2 -> main lourde (siege %d) : defausse rendue, pas payee" % seat,
                         [played.get("discard"), sorted(s.joker_hand[seat])], [1, ["embuscade", "feu_de_paille2", "kermesse", "miroir"]]))
        J.spend(s, seat, "feu_de_paille2", played)
        oks.append(check("feu de paille2 -> main lourde (siege %d) : payee apres lui, une seule fois en defausse" % seat,
                         [len(s.joker_hand[seat]), s.discard[seat].count("feu_de_paille2")], [2, 1]))

    # 515d : pas de remelange en cours de donne sous dominion (boucle Chope Vide3 / Addition2)
    s = st(["chope_vide3", "addition2"])
    s.dominion = True
    s.discard[0] = ["zero", "miroir"]
    oks.append(check("dominion : pioche vide, la defausse attend la donne suivante",
                     [s.can_draw(0), J.make_effect("ardoise2", 0).pointless(s.rules)], [False, True]))
    cast(s, "chope_vide3")
    oks.append(check("dominion : chope vide3 ne pioche rien, garde son energie", [s.joker_hand[0], s.energy[0]], [["addition2"], 4]))
    s.draw_jokers(0, 2, opening=True)
    oks.append(check("dominion : le tirage d'ouverture remelange", len(s.joker_hand[0]), 3))
    s = st(["feu_de_paille2"])
    s.dominion = True
    s.discard[0] = ["chope_vide3"]
    oks.append(check("dominion : feu de paille2 sans pioche", s.play_error(0, "feu_de_paille2"), "pile"))

    s = st(["kermesse", "zero"], ["miroir"])
    oks.append(check("recycler : 1 energie, une nouvelle pioche, une fois par donne",
                     [s.recycle_error("kermesse"), s.recycle("kermesse"), s.joker_hand[0], s.discard[0], s.energy[0],
                      s.recycle_error("zero")], ["", None, ["zero", "miroir"], ["kermesse"], 2, "recycled"]))
    s = st(["kermesse"])
    s.dominion = True
    s.discard[0] = ["zero"]
    oks.append(check("recycler : sans pioche sous dominion", s.recycle_error("kermesse"), "pile"))

    new = sorted(J.DOMINION_REPLACED.values())
    oks.append(check("ids : les 12 au catalogue, hors REPLACED ; les anciens dedans",
                     [all(i in J.CATALOG and (i not in J.REPLACED or i in {**J.BALANCE3_REPLACED, **J.BALANCE4_REPLACED, **J.BALANCE5_REPLACED}) for i in new), all(o in J.REPLACED for o in J.DOMINION_REPLACED)], [True, True]))
    oks.append(check("ids : CASTABLE du reseau inchange (7 actions)", J.CASTABLE,
                     ["coup_de_vent", "coup_du_chapeau", "embuscade", "faux_pas", "inversion", "kermesse", "main_lourde"]))
    oks.append(check("regles du joueur simule : les 12", [j for j in new if j not in X.RULES], []))
    # matchs complets : le joueur simule (style expert) lance les 12, rien ne casse
    import engine.joker_match as jm
    casts = {}
    rng = random.Random(11)
    for _ in range(16):
        cfg = jm.random_config(rng)
        cfg["style"] = "expert"
        cfg["deck"] = cfg["deck"] + new
        m = jm.Match(cfg, rng.randrange(1 << 30))
        for _h in range(jm.HANDS_PER_MATCH):
            hand = m.next_hand()
            jm.play_out(hand, J.heuristic_action)
            m.finish(hand)
            for j in hand.state.cast_ids[0]:
                casts[J.base_id(j)] = casts.get(J.base_id(j), 0) + 1
    print("dominion, lances par le joueur simule :", sorted((k, v) for k, v in casts.items() if k in new))
    oks.append(check("dominion : le joueur simule lance les 12", sorted(j for j in new if not casts.get(j)), []))
    return oks


def review_20261014_tests():
    """whist-4-it 2c63f60 + 6bf4a7c (tests/roguelike_catalog_runner.gd)."""
    from engine import joker_match as jm
    from engine.solitaire import new_solitaire_deal
    oks = []
    # Inversion : aura, chaque pli de la donne a la plus faible.
    state, rules, game = setup()
    rules.play(0, "inversion")
    plays = [(0, card(S, 13)), (1, card(S, 3)), (2, card(S, 14)), (3, card(S, 5))]
    oks.append(check("inversion : le 3 prend", rules.trick_winner(plays, S, S), 1))
    rules.on_trick_resolved(1, plays)
    plays = [(0, card(C, 13)), (1, card(C, 3)), (2, card(C, 14)), (3, card(C, 5))]
    oks.append(check("inversion : aura, le pli suivant aussi", rules.trick_winner(plays, C, S), 1))
    oks.append(check("inversion : lancee par les bots en misere", ("inversion" in J.CASTABLE, J.jtype("inversion")), (True, "aura")))
    # Rachat : un pli de plus au decompte.
    state, rules, game = setup()
    hands = [[card(S, r) for r in range(2, 15)], [card(H, r) for r in range(2, 15)],
             [card(D, r) for r in range(2, 15)], [card(C, r) for r in range(2, 15)]]
    g = new_solitaire_deal(hands, 0, S, 6, 0)
    c = {"type": "solo", "suit": S, "level": 6, "declarer": 0}
    rules.bind(g, c)
    rules.scorer = jm.base_score
    rules.effects = [J.make_effect("rachat", 0)]
    g.tricks_won[:] = [5, 3, 3, 2]
    failed = jm.base_score(g, c)
    g.tricks_won[:] = [6, 3, 3, 2]
    made = jm.base_score(g, c)
    g.tricks_won[:] = [5, 3, 3, 2]
    oks.append(check("rachat : solo a un pli rachete = fait", rules.adjust_deltas(failed, c), made))
    oks.append(check("rachat : plis de la table intacts", g.tricks_won, [5, 3, 3, 2]))
    c = {"type": "solo", "suit": S, "level": 6, "declarer": 1}
    g2 = new_solitaire_deal(hands, 1, S, 6, 0)
    rules.bind(g2, c)
    g2.tricks_won[:] = [3, 6, 2, 2]
    their_made = jm.base_score(g2, c)
    g2.tricks_won[:] = [4, 5, 2, 2]
    their_failed = jm.base_score(g2, c)
    g2.tricks_won[:] = [3, 6, 2, 2]
    oks.append(check("rachat : en defense, un pli pris au declarant", rules.adjust_deltas(their_made, c), their_failed))
    oks.append(check("rachat : rien en misere", rules.adjust_deltas([1, 2, 3, 4], {"type": "misere", "kind": "petite", "declarers": [0]}), [1, 2, 3, 4]))
    oks.append(check("rachat : salle sans soupcon (043f), pot-de-vin a 1", (J.jsuspicion("rachat") > 0, J.jcost("pot_de_vin")), (False, 1)))
    # Cartes sur Table : le contrat porte la main exposee.
    state, rules, game = setup()
    rules.bind(None, None)
    rules.play(0, "cartes_sur_table")
    c = {"type": "solo", "suit": S, "level": 6, "declarer": 1}
    oks.append(check("cartes sur table : contrat expose", (rules.on_contract(c), c.get("exposed"), state.energy[0]), (True, [0], 1)))
    from agents.expert_bot import PublicView
    g3 = new_solitaire_deal([list(h) for h in hands], 1, S, 6, 0)
    g3.set_public_context(dealer=0, bid_summary=None, whisted=False, level_known=True)
    g3.exposed = [0]
    oks.append(check("cartes sur table : l'ExpertBot voit la main", sorted(PublicView(g3, 1).revealed), [0]))
    # Fossoyeur : emballage aussi.
    state, rules, game = setup()
    rules.effects = [J.make_effect("fossoyeur_de_plis", 0)]
    rules.on_trick_resolved(2, [])
    oks.append(check("fossoyeur : pli du partenaire d'emballage", rules.score_bonus[0], 1))
    # Brim Dore : agit depuis le deck.
    st = J.MatchState([["brimborion_dore", "zero"], [], [], []], random.Random(1))
    oks.append(check("brim dore : jamais pioche", (st.curses[0], st.draw_pile[0]), (["brimborion_dore"], ["zero"])))
    # Manche Truquee.
    state, rules, game = setup(trump=H)
    rules.play(0, "manche_truquee")
    plays = [(1, card(S, 14)), (2, card(S, 3)), (3, card(S, 5)), (0, card(S, 2))]
    oks.append(check("manche truquee : le 2 compte comme atout", rules.trick_winner(plays, S, H), 0))
    plays2 = [(1, card(S, 14)), (2, card(H, 14)), (3, card(S, 5)), (0, card(S, 2))]
    oks.append(check("manche truquee (6c54) : l'atout le plus fort, d'office", rules.trick_winner(plays2, S, H), 0))
    oks.append(check("manche truquee (8f41) : son pli compte pour 2, pas celui d'un autre",
                     (rules.trick_value(0, plays), rules.trick_value(1, plays2)), (2, 1)))
    rules.on_trick_resolved(0, plays)
    oks.append(check("manche truquee : portee du pli", rules.trick_winner(plays, S, H), 1))
    rules.bind(game, {"type": "misere", "kind": "grande", "declarers": [1]})
    game.trump_suit = None
    oks.append(check("manche truquee : pointless sans atout", J.make_effect("manche_truquee", 0).pointless(rules), True))
    # Coup du Chapeau.
    state, rules, game = setup()
    rules.play(0, "coup_du_chapeau")
    for w in (0, 0):
        rules.on_trick_resolved(w, [])
    oks.append(check("coup du chapeau : deux de suite, rien", rules.score_bonus[0], 0))
    rules.on_trick_resolved(0, [])
    oks.append(check("coup du chapeau : le troisieme, +6", rules.score_bonus[0], 6))
    # Pourboire.
    state, rules, game = setup()
    rules.play(0, "pourboire")
    rules.on_trick_resolved(0, [])
    rules.play(0, "pourboire")
    rules.on_trick_resolved(1, [])
    oks.append(check("pourboire : +1 sou si pli pris", state.sous_won, 1))
    # Chope Vide.
    state, rules, game = setup()
    rules.play(0, "chope_vide")
    rules.adjust_deltas([0, 0, 0, 0], {"type": "emballage", "declarer": 0, "partner": 2})
    oks.append(check("chope vide : un joker de plus a la suivante", state.next_hand_draws, [1, 0, 0, 0]))
    state, rules, game = setup()
    rules.play(0, "chope_vide")
    state.played_this_hand[0] = 1
    rules.adjust_deltas([0, 0, 0, 0], {"type": "emballage", "declarer": 0, "partner": 2})
    oks.append(check("chope vide : un joker joue, rien", state.next_hand_draws, [0, 0, 0, 0]))
    # Faux Pas (dcf1) : la renonce rendue legale.
    state, rules, game = setup(trump=S)
    hand = [card(H, 3), card(S, 2), card(S, 9)]
    effect = J.make_effect("faux_pas", 0)
    oks.append(check("faux pas : atout legal avec la couleur demandee",
                     sorted(effect.legal_cards(0, hand, H, [card(H, 3)], rules)), sorted(hand)))
    oks.append(check("faux pas : rien pour un autre siege", effect.legal_cards(1, hand, H, [card(H, 3)], rules), [card(H, 3)]))
    oks.append(check("faux pas : pli d'un seul tour", effect.scope, J.TRICK))
    state, rules, game = setup(trump=None)
    oks.append(check("faux pas : pointless sans atout", J.make_effect("faux_pas", 0).pointless(rules), True))
    # Plis doubles en defense (dcf1) : le camp du contrat perd autant de plis, plancher 0.
    state, rules, game = setup(trump=S)
    rules.contract = {"type": "emballage", "declarer": 0, "partner": 2}
    game.tricks_won[:] = [4, 5, 3, 1]
    rules.bonus_tricks = [0, 2, 0, 0]
    seen = []
    rules.counted(lambda: seen.append(game.tricks_won[0] + game.tricks_won[2]))
    oks.append(check("pli double : 2 plis de moins au camp", (seen, game.tricks_won), ([5], [4, 5, 3, 1])))
    rules.bonus_tricks = [0, 20, 0, 0]
    seen = []
    rules.counted(lambda: seen.append(game.tricks_won[0] + game.tricks_won[2]))
    oks.append(check("pli double : plancher 0", seen, [0]))
    oks.extend(spammer_tests())
    oks.extend(elite_tests())
    return oks


def spammer_tests():
    """79ac : elites/boss piochent tout leur deck (+ Pacte du Tenancier),
    3 + SPAMMER_ENERGY[mise] + 2 ⚡ ; Mises Rouge/Noire/Doree."""
    from engine.joker_match import Match
    oks = []
    for mise in range(4):
        m = Match({"kind": "elite", "act": 3, "eye": "points", "deck": ["pourboire"], "mise": mise}, 7)
        m.rules.new_hand(None, None)
        m.state.start_hand()
        deck1 = len(m.state.draw_pile[1]) + len(m.state.discard[1]) + len(m.state.joker_hand[1])
        oks.append(check("spammer mise %d : allumettes elites / joueur" % mise,
                         (m.state.energy[1], m.state.energy[3], m.state.energy[0]),
                         (5 + mise, 5 + mise, 2 - (1 if mise >= 1 else 0))))  # 22d8 : base 2 sous dominion
        oks.append(check("spammer mise %d : SPAMMER_DRAWS pioches (65a7)" % mise,
                         len(m.state.joker_hand[1]), min(J.SPAMMER_DRAWS, deck1)))
        oks.append(check("spammer mise %d : pacte dans le deck, seuil de l'Oeil" % mise,
                         ("pacte_du_tenancier" in m.state.curses[1], m.state.eye_threshold),
                         (True, 8 if mise >= 2 else 10)))
    for boss, mise, want in (("moine", 2, ("moine",)), ("moine", 3, ("moine", "baronne")),
                             ("baronne", 3, ("baronne", "moine")), ("fossoyeur", 3, ("fossoyeur", "baronne"))):
        m = Match({"kind": "boss", "boss": boss, "act": 2, "eye": "points", "mise": mise}, 3)
        oks.append(check("mise %d %s : regles de boss" % (mise, boss),
                         (m.bosses, any(isinstance(e, J.BaronneSees) for e in m.rules.curses), m.state.spammers),
                         (want, "baronne" in want, [2])))
    m = Match({"kind": "boss", "boss": "moine", "act": 1, "eye": "points", "mise": 0}, 5)
    m.rules.new_hand(None, None)
    m.state.start_hand()
    oks.append(check("boss mise 0 : 5 allumettes, joueur 2 (22d8)", (m.state.energy[2], m.state.energy[0]), (5, 2)))
    return oks



def elite_tests():
    """3d47 (elite_decks.gd) : contrat attitre (2 familles differentes, deck
    fixe), biais d'enchere d'un pli, adaptation en defense a l'acte III
    (jokers empruntes jamais defausses)."""
    from agents import expert_bot
    from engine.bidding import Bidding, bid_action_to_dict
    from engine.joker_match import Match, specialty_bid
    oks = []
    seen = set()
    for seed in range(40):
        m = Match({"kind": "elite", "act": 1 + seed % 3, "eye": "points", "deck": [], "mise": 0}, seed)
        f1, f3 = m.specialties[1], m.specialties[3]
        seen.add((f1, f3))
        if f1 == f3 or m.adapts != ([1, 3] if m.config["act"] >= 3 else []):
            break
        deck = J.SPECIALTY_DECKS[f1]  # dc78 : les maudits (cavalier_seul) vont dans les curses
        if (sorted(m.state.draw_pile[1]) != sorted(j for j in deck if not J.acts_from_deck(j))
                or ("cavalier_seul" in m.state.curses[1]) != (f1 == "solo")):
            break
    oks.append(check("elites : 2 familles differentes, deck fixe, adaptees a l'acte III", seed, 39))
    oks.append(check("elites : les 6 paires de familles sortent", len(seen), 6))
    m = Match({"kind": "boss", "boss": "grand_maitre", "act": 3, "eye": "points", "mise": 0}, 1)
    oks.append(check("boss : deck du Grand Maitre (dc78), sceau dans les curses",
                     (sorted(m.state.draw_pile[2]), "sceau_du_grand_maitre" in m.state.curses[2]),
                     (sorted(J.BOSS_DECKS["grand_maitre"][:-1]), True)))

    state = J.MatchState([[], ["main_lourde", "kermesse"], [], []], random.Random(0))
    state.joker_hand[1] = ["main_lourde", "kermesse"]
    state.draw_pile[1] = []
    state.energy[1] = 9
    state.adapt(1, J.DEFENCE["trou"])
    state.spend(1, "inversion")
    after_spend = (sorted(state.discard[1]), sorted(state.joker_hand[1]))
    state.end_hand()
    oks.append(check("adaptation : main mise de cote, emprunt joue hors defausse", after_spend,
                     (["kermesse", "main_lourde"], ["coup_du_chapeau", "inversion", "kermesse"])))
    oks.append(check("adaptation : empruntes retires en fin de donne", (sorted(state.discard[1]), state.joker_hand[1],
                     state.borrowed[1]), (["kermesse", "main_lourde"], [], [])))

    rng = random.Random(5)
    kinds = {"emballage": set(), "solo": set(), "misere": set()}
    bad = 0
    for _ in range(400):
        deck = list(range(52))
        rng.shuffle(deck)
        hands = [sorted(deck[i * 13:(i + 1) * 13]) for i in range(4)]
        for fam in kinds:
            b = Bidding(0)
            seat = b.turn
            hand = hands[seat]
            if expert_bot.choose_bid(b, seat, hand) != expert_bot.ACTION_PASS:
                continue
            a = specialty_bid(fam, hand, b, seat)
            if a is None:
                continue
            info = bid_action_to_dict(a)
            kinds[fam].add(info["action"] if fam != "misere" else info["kind"])
            if fam == "solo" and info["action"] == "solo" and info["level"] > expert_bot.estimate_tricks(hand, info["suit"]) + J.BID_SLACK["solo"]:
                bad += 1
    oks.append(check("biais : annonces de la famille seulement", (kinds["emballage"] <= {"propose", "emballer"},
                     kinds["solo"] <= {"solo", "propose"}, kinds["misere"] <= {"etalee", "grande"}, bool(kinds["misere"]), bad),
                     (True, True, True, True, 0)))

    adapted = borrowed_left = 0
    for seed in range(12):
        m = Match({"kind": "elite", "act": 3, "eye": "points", "deck": [], "mise": 0}, 100 + seed)
        for _ in range(3):
            hand = m.next_hand()
            for s in m.adapts:
                if m.state.borrowed[s]:
                    adapted += 1
                    if s in J.attackers(hand.contract):
                        borrowed_left += 1
        m.state.end_hand()
        borrowed_left += sum(len(b) for b in m.state.borrowed)
    oks.append(check("acte III : des elites s'adaptent, jamais en attaque", (adapted > 0, borrowed_left), (True, 0)))
    return oks


def misere_setup(declarers=(1,)):
    state, rules, game = setup()
    rules.bind(game, {"type": "misere", "kind": "grande", "declarers": list(declarers)})
    return state, rules, game


def jokers_joues_tests():
    """65a7 (whist-4-it d74be81, 48b2dc3, ff4b72a, f31712b) : 2 cases d'effet
    de donne (3 spammers), defausse remuneree, 5 pioches, jokers de misere."""
    from engine.joker_match import Match
    oks = []
    # 2 cases : le 3e remplace la plus ancienne, l'effet remplace s'arrete
    state, rules, game = setup()
    state.energy[1] = 9
    r1, r2 = rules.play(1, "kermesse"), rules.play(1, "inversion")
    r3 = rules.play(1, "coup_du_chapeau")
    oks.append(check("cases : 2 libres puis remplacement de la plus ancienne",
                     (r1.get("case"), r2.get("case"), r3.get("case"), r3.get("replaced")), (0, 1, 0, "kermesse")))
    oks.append(check("cases : kermesse remplacee ne compte plus", sorted(e.id for e in rules.effects),
                     ["coup_du_chapeau", "inversion"]))
    oks.append(check("cases : un sort immediat ne prend pas de case", "case" in rules.play(1, "coup_de_vent"), False))
    # piege parti : bot_case reprend sa case avant la plus ancienne
    state, rules, game = setup()
    rules.play(1, "kermesse")
    rules.play(1, "collet")
    rules.effects[-1].spent = True
    rules.on_trick_resolved(1, [(0, card(H, 2)), (1, card(H, 3)), (2, card(H, 4)), (3, card(H, 5))])
    oks.append(check("cases : piege parti remplace d'abord", rules.bot_case(1), 1))
    # passif : arme seulement s'il reste une case
    state, rules, game = setup()
    rules.play(0, "kermesse")
    rules.play(0, "inversion")
    state.draw_pile[0] = ["chope_vide"]
    state.draw_jokers(0, 1)
    oks.append(check("passif sans case : dort dans la main", (state.joker_hand[0], rules.armed(0, "chope_vide")),
                     (["chope_vide"], False)))
    oks.append(check("passif qui dort : defausse +1", state.discard_gain(0, "chope_vide"), 1))
    state, rules, game = setup()
    state.draw_pile[0] = ["chope_vide"]
    state.draw_jokers(0, 1)
    oks.append(check("passif arme : defausse 0", (rules.armed(0, "chope_vide"), state.discard_gain(0, "chope_vide")),
                     (True, 0)))
    state.discard_joker(0, "chope_vide")
    oks.append(check("passif defausse : case liberee", rules.free_case(0), 0))
    # defausse remuneree
    state, rules, game = setup()
    state.joker_hand[1] = ["kermesse", "embuscade", "zero"]
    state.energy[1] = 0
    oks.append(check("defausse : +1", (state.discard_joker(1, "zero"), state.energy[1]), (1, 1)))
    state.to_discard[1] = 1
    oks.append(check("defausse due (Main Lourde) : 0", (state.discard_joker(1, "embuscade"), state.to_discard[1]), (0, 0)))
    state.joker_hand[0] = ["zero"]
    state.dry_hand = True
    oks.append(check("sans allumettes : la defausse du joueur rapporte 0", state.discard_gain(0, "zero"), 0))
    state.next_hand_malus = J.NO_ENERGY
    state.start_hand()
    oks.append(check("start_hand : dry_hand d'apres la sanction", state.dry_hand, True))
    # _bot_fuel : kermesse (2) voulue avec 1 energie -> zero (jamais lance) defausse, puis lancable
    state, rules, game = setup()
    hand = J.JokerHand(game, rules.contract, state, rules)
    state.joker_hand[1] = ["kermesse", "zero"]
    state.energy[1] = 1
    oks.append(check("fuel : defausse le joker inutile", (hand.fuel(1), state.joker_hand[1], state.energy[1]),
                     (True, ["kermesse"], 2)))
    oks.append(check("fuel : plus rien a defausser", hand.fuel(1), False))
    # spammers : 3 cases, 5 pioches
    m = Match({"kind": "elite", "act": 1, "eye": "points", "deck": [], "mise": 0}, 7)
    oks.append(check("spammers : 3 cases, joueur 2", [len(c) for c in m.rules.cases], [2, 3, 2, 3]))
    m.rules.new_hand(None, None)
    oks.append(check("spammers : cases gardees a la donne suivante", [len(c) for c in m.rules.cases], [2, 3, 2, 3]))
    # Defausse Discrete : dans ma misere, pas oblige de fournir
    state, rules, game = misere_setup((0,))
    hand0 = sorted(game.hands[0])
    led = H
    classic = len(J.legal_plays(hand0, led))
    rules.play(0, "defausse_discrete")
    oks.append(check("defausse discrete : toute la main", (classic < len(hand0), len(rules.legal_cards(hand0, led, 0))),
                     (True, len(hand0))))
    oks.append(check("defausse discrete : pas les autres", len(rules.legal_cards(game.hands[1], led, 1)),
                     len(J.legal_plays(game.hands[1], led))))
    state, rules, game = setup()
    oks.append(check("defausse discrete : hors de ma misere = pointless",
                     J.make_effect("defausse_discrete", 0).pointless(rules), True))
    # Meche Courte : +1 par pli perdu dans sa misere, 3 max, le 3e pioche un joker (8f41)
    state, rules, game = misere_setup((0,))
    rules.play(0, "meche_courte")
    state.energy[0] = 0
    state.joker_hand[0], state.draw_pile[0] = [], ["zero"]
    for _ in range(4):
        rules.on_trick_resolved(1, [(0, card(H, 2)), (1, card(H, 9)), (2, card(H, 3)), (3, card(H, 4))])
    rules.on_trick_resolved(0, [(0, card(H, 14)), (1, card(H, 9)), (2, card(H, 3)), (3, card(H, 4))])
    oks.append(check("meche courte : +1 par pli perdu, 3 max, joker au 3e", (state.energy[0], state.joker_hand[0]), (3, ["zero"])))
    # La Tournee : le declarant vise fournit sa plus forte
    state, rules, game = misere_setup((1,))
    oks.append(check("la tournee : cible = declarant adverse seulement",
                     [J.make_effect("la_tournee", 0).accepts_target(s, rules) for s in range(4)],
                     [False, True, False, False]))
    oks.append(check("la tournee : mauvaise cible refusee", rules.play(0, "la_tournee", 2).get("error"), "target"))
    rules.play(0, "la_tournee", 1)
    h1 = sorted(game.hands[1])
    follow = [c for c in h1 if c // 13 == H]
    oks.append(check("la tournee : plus forte de la demandee", rules.legal_cards(h1, H, 1), [max(follow)]))
    rules.on_trick_resolved(0, [(0, card(H, 14))])
    oks.append(check("la tournee (8f41) : toute la donne", rules.legal_cards(h1, H, 1), [max(follow)]))
    state, rules, game = misere_setup((1,))
    game.current_trick = [(1, sorted(game.hands[1])[0])]
    oks.append(check("la tournee (8f41) : plus d'erreur played", rules.play(0, "la_tournee", 1).get("error"), None))
    oks.append(check("la tournee : declarant d'un autre contrat = pointless",
                     J.make_effect("la_tournee", 0).pointless(setup()[1]), True))
    # Cadeau Empoisonne : sa prochaine defausse prend le pli, une fois
    state, rules, game = misere_setup((1,))
    rules.play(0, "cadeau_empoisonne", 1)
    plays = [(0, card(H, 9)), (1, card(C, 2)), (2, card(H, 14)), (3, card(H, 3))]
    oks.append(check("cadeau empoisonne : la defausse prend le pli", rules.trick_winner(plays, H, None), 1))
    rules.on_trick_resolved(1, plays)
    oks.append(check("cadeau empoisonne (8f41) : a chaque fois", rules.trick_winner(plays, H, None), 1))
    # Treizieme Carte (8f41) : dans la misere de son porteur, sa carte des 4 derniers plis perd toujours
    state, rules, game = misere_setup((0,))
    rules.play(0, "treizieme_carte")
    game.trick_count = 9
    plays = [(1, card(H, 2)), (2, card(H, 3)), (3, card(H, 4)), (0, card(H, 14))]
    oks.append(check("treizieme : plus refusee dans sa misere, sa carte y perd", rules.trick_winner(plays, H, None), 3))
    game.trick_count = 8
    oks.append(check("treizieme : avant les 4 derniers plis, inchange", rules.trick_winner(plays, H, None), 0))
    # Obs v3 (30/10) : le reseau voit ce que voit le joueur
    from agents import joker_expert as X
    from engine import joker_match as jm, joker_obs as O
    hand = jm.Match(jm.random_config(random.Random(1)), 1).next_hand()
    hand.state.suspicion = 5
    obs = O.build(hand, 1)
    oks.append(check("obs v3 : taille", len(obs), O.OBS_DIM))
    oks.append(check("obs v3 : ma main exacte", sum(obs[O.OFFSETS["my_cards"]:O.OFFSETS["played"]]), len(hand.game.hands[1])))
    oks.append(check("obs v3 : jauge / seuil", obs[O.OFFSETS["suspicion"]], 5 / hand.state.eye_threshold))
    oks.append(check("obs v3 : siege relatif du joueur", obs[O.OFFSETS["player_seat"] + 3], 1.0))
    hand.state.suspicion = hand.state.eye_threshold - 2
    oks.append(check("garde-fou Oeil : joker suspect qui remplit la jauge", X.eye_risk(hand.state, "pot_de_vin"), True))
    oks.append(check("garde-fou Oeil : joker sans Soupcon", X.eye_risk(hand.state, "kermesse"), False))
    hand.state.suspicion -= 1
    oks.append(check("garde-fou Oeil : sous le seuil", X.eye_risk(hand.state, "pot_de_vin"), False))
    strong = [card(s, r) for s in range(4) for r in (14, 13, 12)] + [card(H, 11)]
    oks.append(check("pot-de-vin : pas sur une main sans misere", X.bid_rule({"hand": strong, "est_tricks": 13}, "pot_de_vin")[0], X.NO))
    oks.extend(combo_tests())
    return oks


def balance_55e9_tests():
    """55e9 (whist-4-it, equilibrage 15/11) : couts Double Valet / Lune Noire, 3 jokers recycles."""
    oks = []
    from agents import joker_expert as X
    oks.append(check("55e9 : couts Double Valet 2, Lune Noire 1", (J.jcost("double_valet"), J.jcost("lune_noire")), (2, 1)))
    new = sorted(J.BALANCE_REPLACED.values())
    oks.append(check("55e9 : nouveaux au catalogue hors REPLACED, anciens dedans",
                     [all(i in J.CATALOG and (i not in J.REPLACED or i in {**J.BALANCE3_REPLACED, **J.BALANCE4_REPLACED, **J.BALANCE5_REPLACED}) for i in new), all(o in J.REPLACED for o in J.BALANCE_REPLACED)],
                     [True, True]))
    oks.append(check("55e9 : CASTABLE du reseau inchange", J.CASTABLE,
                     ["coup_de_vent", "coup_du_chapeau", "embuscade", "faux_pas", "inversion", "kermesse", "main_lourde"]))
    oks.append(check("55e9 : regles du joueur simule", [j for j in new if j not in X.RULES], []))
    oks.append(check("55e9 : Beau Valet2 dans la famille des valets", "beau_valet2" in J.VALET_FAMILY, True))
    oks.append(check("55e9 : types/raretes/couts", [J.CATALOG[j][:3] for j in ("beau_valet2", "meche_courte2", "defausse_discrete2")],
                     [("sort", "comptoir", 0), ("aura", "comptoir", 1), ("sort", "salle", 1)]))
    # Beau Valet2 : une pioche par Valet (vraie carte), 3 max ; pointless sans Valet ou sans pioche
    state, rules, game = combo_state(["beau_valet2"])
    game.hands[0] = [card(s, 11) for s in range(4)] + [card(H, 2)]
    state.draw_pile[0] = ["zero", "miroir", "kermesse", "traitre"]
    eff = J.make_effect("beau_valet2", 0)
    oks.append(check("beau valet2 : bot_wants avec Valets", (eff.pointless(rules), eff.bot_wants(rules)), (False, True)))
    cast(state, rules, "beau_valet2")
    oks.append(check("beau valet2 : 4 Valets -> 3 pioches", len(state.joker_hand[0]), 3))
    state, rules, game = combo_state(["beau_valet2"])
    game.hands[0] = [card(H, 2), card(S, 12)]
    state.draw_pile[0] = ["zero"]
    oks.append(check("beau valet2 : sans Valet = pointless no_jack",
                     (J.make_effect("beau_valet2", 0).pointless(rules), J.make_effect("beau_valet2", 0).pointless_reason()), (True, "no_jack")))
    state, rules, game = combo_state(["beau_valet2"])
    game.hands[0] = [card(H, 11)]
    state.dominion = True
    state.draw_pile[0], state.discard[0] = [], ["zero"]
    oks.append(check("beau valet2 : rien a piocher = pointless", J.make_effect("beau_valet2", 0).pointless(rules), True))
    # Meche Courte2 : tout contrat, pli gagne par un adversaire (pas le partenaire), 3 max, pioche au 3e
    state, rules, game = setup()  # emballage 0 + 2 contre 1 + 3
    rules.play(0, "meche_courte2")
    state.energy[0] = 0
    state.joker_hand[0], state.draw_pile[0] = [], ["zero"]
    rules.on_trick_resolved(2, [(0, card(H, 2)), (1, card(H, 3)), (2, card(H, 9)), (3, card(H, 4))])
    oks.append(check("meche courte2 : pli du partenaire ne compte pas", state.energy[0], 0))
    for _ in range(4):
        rules.on_trick_resolved(1, [(0, card(H, 2)), (1, card(H, 9)), (2, card(H, 3)), (3, card(H, 4))])
    oks.append(check("meche courte2 : +1 par pli perdu, 3 max, joker au 3e", (state.energy[0], state.joker_hand[0]), (3, ["zero"])))
    oks.append(check("meche courte2 : jamais pointless", J.make_effect("meche_courte2", 0).pointless(rules), False))
    # Defausse Discrete2 : tout contrat, ce pli -- toute la main, ma carte ne gagne pas
    state, rules, game = setup()
    hand0 = sorted(game.hands[0])
    rules.play(0, "defausse_discrete2")
    oks.append(check("defausse discrete2 : toute la main hors misere", len(rules.legal_cards(hand0, H, 0)), len(hand0)))
    oks.append(check("defausse discrete2 : pas les autres", len(rules.legal_cards(game.hands[1], H, 1)),
                     len(J.legal_plays(game.hands[1], H))))
    plays = [(1, card(H, 5)), (2, card(H, 3)), (3, card(H, 4)), (0, card(H, 14))]
    oks.append(check("defausse discrete2 : ma carte ne gagne pas", rules.trick_winner(plays, H, S), 1))
    plays = [(1, card(H, 5)), (2, card(H, 3)), (3, card(H, 4)), (0, card(S, 14))]
    oks.append(check("defausse discrete2 : meme ma coupe", rules.trick_winner(plays, H, S), 1))
    rules.on_trick_resolved(1, plays)
    oks.append(check("defausse discrete2 : portee du pli", len(rules.legal_cards(hand0, H, 0)), len(J.legal_plays(hand0, H))))
    return oks


def balance_3fed_tests():
    """3fed (whist-4-it fe40498) : Fumee de Pipe2, contre tests/balance_jokers_runner.gd _fumee_de_pipe."""
    oks = []
    from agents import joker_expert as X
    oks.append(check("3fed : catalogue, ancienne remplacee, hors CASTABLE",
                     (J.CATALOG["fumee_de_pipe2"][:3], "fumee_de_pipe" in J.REPLACED, "fumee_de_pipe2" in J.CASTABLE, "fumee_de_pipe2" in X.RULES),
                     (("aura", "comptoir", 1), True, False, True)))
    state, rules, game = combo_state(["fumee_de_pipe2", "livre_de_comptes", "livre_de_comptes", "lune_noire"])
    state.energy[0] = 9
    state.draw_pile[0] = ["zero", "miroir", "kermesse"]
    cast(state, rules, "fumee_de_pipe2")
    oks.append(check("fumee2 : ne pioche rien elle-meme", state.joker_hand[0], ["livre_de_comptes", "livre_de_comptes", "lune_noire"]))
    J.spend(state, 0, "livre_de_comptes", {})
    oks.append(check("fumee2 : un joker qui chauffe -> jauge + 1 pioche", (state.suspicion, state.joker_hand[0]),
                     (4, ["livre_de_comptes", "lune_noire", "kermesse"])))
    J.spend(state, 0, "livre_de_comptes", {})
    oks.append(check("fumee2 : un autre", (state.suspicion, state.joker_hand[0]), (8, ["lune_noire", "kermesse", "miroir"])))
    J.spend(state, 0, "lune_noire", {})
    oks.append(check("fumee2 : 2 max", (state.suspicion, state.joker_hand[0]), (10, ["kermesse", "miroir"])))
    state, rules, game = combo_state(["fumee_de_pipe2", "kermesse"])
    state.energy[0] = 9
    state.draw_pile[0] = ["zero", "miroir"]
    cast(state, rules, "fumee_de_pipe2")
    J.spend(state, 0, "kermesse", {})
    oks.append(check("fumee2 : un joker qui ne chauffe pas : rien", state.joker_hand[0], []))
    return oks


def skill_cc0e_tests():
    """Lot 2 du jeu de skill 26/12 (whist-4-it 80b78faa), contre tests/balance_jokers_runner.gd."""
    import engine.joker_match as jm
    from agents import joker_expert as X
    from engine.whisted import deal_packets, is_jeu_blanc, shuffled_full_deck, undeal_packets
    oks = []
    new = list(J.BALANCE4_REPLACED.values()) + ["carte_maitresse"]
    oks.append(check("cc0e : type, rarete, cout", [J.CATALOG[j][:3] for j in new],
                     [("piege", "comptoir", 1), ("aura", "comptoir", 0), ("sort", "comptoir", 1), ("sort", "salle", 0)]))
    oks.append(check("cc0e : anciens remplaces, hors CASTABLE, une regle chacun",
                     (all(j in J.REPLACED for j in J.BALANCE4_REPLACED), [j for j in new if j in J.CASTABLE or j in J.REPLACED],
                      [j for j in new if j not in X.RULES or j not in X.PLAYER_PRIORITY]), (True, [], [])))
    # Contre-Espionnage : l'ancien une fois et la jauge tombe, le nouveau toute la donne et elle reste
    for jid, want in (("contre_espionnage", [(0, 0), (-20, 0)]), ("contre_espionnage2", [(0, 10), (0, 10)])):
        state, rules, game = combo_state([])
        rules.play(0, jid)
        for _ in range(3):
            rules.sanction_shield(0)  # la question ne consomme rien
        got = []
        for _ in range(2):
            state.suspicion = 10
            J.watch_eye(state, rules, "points", "regard_furtif")
            got.append((rules.score_bonus[0], state.suspicion))
        oks.append(check(jid + " : deux sanctions", got, want))
    state, rules, game = combo_state([])
    rules.play(1, "contre_espionnage2")
    oks.append(check("contre-espionnage : son seul proprietaire", (rules.sanction_shield(0), rules.sanction_shield(1) is not None), (None, True)))
    # Coeur de Zinneke3 (atout pique)
    state, rules, game = combo_state([])
    rules.play(0, "coeur_de_zinneke3")
    rules.current_trump = S
    got = []
    for w, c in ((0, card(H, 11)), (1, card(H, 9)), (0, card(S, 9)), (0, card(H, 10)), (0, card(C, 2)), (0, card(H, 3))):
        rules.on_trick_resolved(w, [(0, c)])
        got.append(rules.score_bonus[0])
    oks.append(check("zinneke3 : 10 ou moins hors atout, 2 fois", got, [0, 0, 0, 3, 6, 6]))
    # Carte Maitresse : dame de coeur entamee, coupee par le siege 1
    def ruffed(mine, others, jokers=((0, "carte_maitresse"),), trump=S):
        state, rules, game = combo_state([])
        for seat, j in jokers:
            rules.play(seat, j)
        plays = [(0, mine), (1, card(S, 2)), (2, card(H, 4)), (3, card(H, 5))]
        game.hands = [[mine], [plays[1][1]], [plays[2][1]] + others, [plays[3][1]]]
        return rules.trick_winner(plays, J.suit_of(mine), trump)
    oks.append(check("carte maitresse : plus forte restante, pas coupee", ruffed(card(H, 12), []), 0))
    oks.append(check("carte maitresse : sans elle, coupee", ruffed(card(H, 12), [], ()), 1))
    oks.append(check("carte maitresse : le roi est encore la", ruffed(card(H, 12), [card(H, 13)]), 1))
    oks.append(check("carte maitresse : l'As est exclu", ruffed(card(H, 14), []), 1))
    oks.append(check("carte maitresse : contre la Manche Truquee d'un autre", ruffed(card(H, 12), [], ((0, "carte_maitresse"), (1, "manche_truquee"))), 0))
    oks.append(check("b0f7 : avec sa propre Manche Truquee, il prend le pli", ruffed(card(H, 12), [], ((0, "carte_maitresse"), (0, "manche_truquee"))), 0))
    state, rules, game = combo_state([])
    game.trump_suit = None
    oks.append(check("carte maitresse : inutile sans atout", J.make_effect("carte_maitresse", 0).pointless(rules), True))
    # Croupier Endormi4
    state, rules, game = combo_state(["croupier_endormi4", "croupier_endormi4"])
    cast(state, rules, "croupier_endormi4")
    oks.append(check("croupier4 : une coupe due, pas deux", (rules.cuts_owed[0], state.play_error(0, "croupier_endormi4")), (True, "no_cut")))
    rules.cuts_owed[0], rules.last_hand = False, True
    oks.append(check("croupier4 : refuse a la derniere donne", state.play_error(0, "croupier_endormi4"), "no_cut"))
    pack = shuffled_full_deck(random.Random(3))
    oks.append(check("undeal_packets : inverse de deal_packets", all(undeal_packets(deal_packets(pack, s), s) == pack for s in range(4)), True))
    m = jm.Match({"kind": "elite", "act": 1, "eye": "", "deck": [], "style": "none"}, 7)
    hands = deal_packets(pack, 1)
    oks.append(check("croupier4 : rien de du, donne inchangee", m._cut(hands, 0) is hands, True))
    seen, offer = [], m.state.offer_choice
    m.state.offer_choice = lambda seat, choice: (seen.append(choice["options"]), offer(seat, choice))
    m.rules.cuts_owed[0] = True
    got = m._cut(hands, 0)
    oks.append(check("croupier4 : 3 coupes, la plus haute carte en main",
                     (len(seen[0]), got[0][0] == max(seen[0], key=lambda c: c % 13), is_jeu_blanc(got), sorted(sum(got, [])) == list(range(52)),
                      m.rules.cuts_owed[0], m.rules.cut_point, m.state.choices[0]), (3, True, False, True, False, -1, {})))
    m.rules.cuts_owed[0] = True
    oks.append(check("croupier4 : meme donne, meme offre", m._cut(hands, 0), got))
    m = jm.Match({"kind": "boss", "boss": "moine", "act": 1, "eye": "", "deck": [], "style": "none"}, 7, [(hands, 0, False), (hands, 0, True)])
    m.rules.cuts_owed[0], owed = True, []
    for _ in range(2):
        m.next_hand()
        owed.append(m.rules.cuts_owed[0])
    oks.append(check("croupier4 : reporte apres un Brimborion", owed, [True, False]))
    # matchs complets
    casts = {}
    rng = random.Random(26)
    for _ in range(12):
        cfg = jm.random_config(rng)
        cfg["style"], cfg["deck"] = "expert", new * 2
        m = jm.Match(cfg, rng.randrange(1 << 30))
        for _h in range(jm.HANDS_PER_MATCH):
            hand = m.next_hand()
            jm.play_out(hand, J.heuristic_action)
            m.finish(hand)
            for j in hand.state.cast_ids[0]:
                casts[j] = casts.get(j, 0) + 1
    print("cc0e, lances par le joueur simule :", sorted(casts.items()))
    oks.append(check("cc0e : les 4 sont lances en match", sorted(casts), sorted(new)))
    return oks


def lot3(hands, jokers=(), pile=(), contract=None):
    """tests/skill_jokers_runner.gd::_state : 0 et 2 jouent un Emballage a coeur, le siege 0 entame."""
    state, rules, game = setup(H)
    game.hands = [[card("HDCS".index(c[-1]), {"A": 14, "K": 13, "Q": 12, "J": 11}.get(c[:-1]) or int(c[:-1])) for c in h] for h in hands]
    game.turn = 0
    if contract is not None:
        rules.contract = contract
    state.dominion = True
    state.draw_pile[0] = list(pile)
    state.energy = [3] * 4
    state.joker_hand[0] = list(jokers)
    return state, rules, J.JokerHand(game, rules.contract, state, rules)


def skill_d6eb_tests():
    """Lot 3 du jeu de skill 27/12 (whist-4-it 609d754e), contre tests/skill_jokers_runner.gd."""
    import engine.joker_match as jm
    from agents import expert_bot
    from agents import joker_expert as X
    oks = []

    def ids(*names):
        return [lot3([[n]] + [[]] * 3)[2].game.hands[0][0] for n in names]

    def throw(state, rules, hand, jid, target=-1):
        error = state.play_error(0, jid)
        if error:
            return {"error": error}
        played = rules.play(0, jid, target)
        if not played.get("error"):
            J.spend(state, 0, jid, played)
            if played.get("card") is not None:
                hand.step_joker_card(0, played["card"], jid)
        return played

    def play(hand, *cards):
        for c in ids(*cards):
            hand.step(hand.game.turn, c)

    def legal(hand, seat):
        led = hand.rules.led_suit()
        return hand.rules.legal_cards(hand.game.hands[seat], led, seat)

    def pick(state, name):
        return state.choose(0, [state.choices[0]["options"].index(ids(name)[0])])

    new = list(J.BALANCE5_REPLACED.values()) + list(J.BALANCE5_NEW)
    oks.append(check("d6eb : anciens remplaces, nouveaux hors CASTABLE et hors REPLACED",
                     (all(j in J.REPLACED for j in J.BALANCE5_REPLACED), [j for j in new if j in J.CASTABLE or j in J.REPLACED]), (True, [])))
    oks.append(check("d6eb : une regle et une priorite chacun",
                     [j for j in new if J.jtype(j) not in ("passif", "enchere") and (j not in X.RULES or j not in X.PLAYER_PRIORITY)], []))
    # Coup d'Oeil
    s, r, h = lot3([["2S", "3S"], ["AS", "2H"], ["4C", "5C"], ["6S", "7S"]], ["coup_d_oeil2"] * 2)
    oks.append(check("coup d'oeil2 : sans couleur, refuse", throw(s, r, h, "coup_d_oeil2").get("error"), "target"))
    oks.append(check("coup d'oeil2 : combien chacun", throw(s, r, h, "coup_d_oeil2", S), {"suit": S, "counts": [2, 1, 0, 2]}))
    oks.append(check("coup d'oeil2 : une fois par donne", throw(s, r, h, "coup_d_oeil2", H).get("error"), "once"))
    # Regard Furtif
    hands = [["2S", "3C"], ["AS", "4S"], ["5S", "6C"], ["7S", "8C"]]
    s, r, h = lot3(hands, ["regard_furtif2"])
    oks.append(check("regard furtif2 : jamais le partenaire", r.play(0, "regard_furtif2", 2).get("error"), "target"))
    throw(s, r, h, "regard_furtif2", 1)
    oks.append(check("regard furtif2 : sa main au choix", (len(s.choices[0]["options"]), pick(s, "AS")), (2, "")))
    play(h, "2S")
    oks.append(check("regard furtif2 : l'As bloque", legal(h, 1), ids("4S")))
    play(h, "4S", "5S", "7S")
    oks.append(check("regard furtif2 : ce pli seulement", legal(h, 1), ids("AS")))
    s, r, h = lot3([["2S"], ["AS"], ["5S"], ["7S"]], ["regard_furtif2"])
    throw(s, r, h, "regard_furtif2", 1)
    pick(s, "AS")
    play(h, "2S")
    oks.append(check("regard furtif2 : sa seule carte legale reste legale", legal(h, 1), ids("AS")))
    s, r, h = lot3(hands, ["complice2", "regard_furtif2"])
    throw(s, r, h, "complice2")
    throw(s, r, h, "regard_furtif2", 1)
    oks.append(check("regard furtif2 : double, deux cartes", (s.choices[0]["max"], s.choose(0, [0, 1])), (2, "")))
    s, r, h = lot3(hands, ["regard_furtif2"], contract={"type": "misere", "kind": "grande", "declarers": [1]})
    oks.append(check("regard furtif2 : contre une misere, voit sans bloquer",
                     (len(throw(s, r, h, "regard_furtif2", 1)["seen"]), s.choices[0]), (2, {})))
    # L'Addition
    for pair, want in ((0, (4, ["zero"], 0)), (1, (4, [], 2)), (2, (2, ["zero"], 2)), (-1, (4, ["zero"], 0))):
        s, r, h = lot3([["2S"], ["3S"], ["4S"], ["5S"]], ["addition3"], ["zero"])
        throw(s, r, h, "addition3", pair)
        oks.append(check("addition3 : paire %d" % pair, (s.energy[0], s.joker_hand[0], s.sous_won), want))
    # Cartes sur Table
    s, r, h = lot3([["2S", "3S", "4S", "5C"], ["AS"], ["6S"], ["7S"]], ["cartes_sur_table3"])
    r.game.exposed_suits = []
    oks.append(check("cartes sur table3 : une seule carte, refuse", throw(s, r, h, "cartes_sur_table3", C).get("error"), "target"))
    throw(s, r, h, "cartes_sur_table3", S)
    oks.append(check("cartes sur table3 : 3 cartes, +1, la couleur au contrat", (s.energy[0], r.contract["exposed_suits"]), (4, [[0, S]])))
    oks.append(check("cartes sur table3 : les bots lisent cette couleur seule", expert_bot.PublicView(r.game, 1).revealed, {(0, S): ids("2S", "3S", "4S")}))
    oks.append(check("cartes sur table3 : une fois au contrat", r.on_contract(r.contract), False))
    # Miroir
    first = ("AS", "KS", "QS", "JS")
    s, r, h = lot3([["AS", "2C", "9D"], ["KS", "3C", "4C"], ["QS", "5C", "6C"], ["JS", "7C", "8C"]], ["miroir2"])
    oks.append(check("miroir2 : rien a copier au premier pli", s.play_error(0, "miroir2"), "no_copy"))
    play(h, *first)
    r.game.turn = 1
    play(h, "4C", "6C", "8C")
    oks.append(check("miroir2 : doit fournir trefle, pas de pique", s.play_error(0, "miroir2"), "no_copy"))
    s, r, h = lot3([["AS", "9D", "8D"], ["KS", "3C", "4C"], ["QS", "5C", "6C"], ["2H", "7C", "8C"]], ["miroir2"])
    play(h, "AS", "KS", "QS", "2H")
    r.game.turn = 1
    play(h, "4C", "6C", "8C")
    oks.append(check("miroir2 : sans trefle, les quatre", J.targets_of(J.make_effect("miroir2", 0), 0, r), [0, 1, 2, 3]))
    throw(s, r, h, "miroir2", 3)
    oks.append(check("miroir2 : l'atout copie coupe", r.trick_winners[1], 0))
    # Pourboire
    for told, sous in ((1, 3), (0, 0), (2, 0)):
        s, r, h = lot3([["AS", "2C", "2D"], ["3S", "AC", "AD"], ["4S", "3C", "3D"], ["5S", "4C", "4D"]], ["pourboire2"])
        throw(s, r, h, "pourboire2", told)
        play(h, "AS", "3S", "4S", "5S", "2C", "AC", "3C", "4C", "AD", "3D", "4D", "2D")
        oks.append(check("pourboire2 : 1 pli pris, %d annonces" % told, s.sous_won, sous))
    s, r, h = lot3([["2S", "2C", "2D"], ["AS", "AC", "AD"], ["4S", "3C", "3D"], ["5S", "4C", "4D"]], ["pourboire2"])
    throw(s, r, h, "pourboire2", 0)
    play(h, "2S", "AS", "4S", "5S", "AC", "3C", "4C", "2C", "AD", "3D", "4D", "2D")
    oks.append(check("pourboire2 : 0 annonce, 0 pris", s.sous_won, 1))
    # L'Impasse
    s, r, h = lot3([["AS", "2S"], ["KS", "3S"], ["4S", "5S"], ["6S", "7S"]], ["impasse"])
    throw(s, r, h, "impasse", 1)
    oks.append(check("impasse : six cartes, la plus haute d'abord", s.choices[0]["options"], ids("KS", "7S", "6S", "5S", "4S", "3S")))
    pick(s, "KS")
    play(h, "AS")
    oks.append(check("impasse : le Roi doit tomber", legal(h, 1), ids("KS")))
    play(h, "KS", "4S", "6S")
    oks.append(check("impasse : depensee", r.effects, []))
    s, r, h = lot3([["AS", "2S"], ["QS", "3S"], ["KS", "5S"], ["6S", "7S"]], ["impasse"])
    throw(s, r, h, "impasse", 1)
    pick(s, "KS")
    play(h, "AS")
    oks.append(check("impasse : mauvais siege, rien de force", len(legal(h, 1)), 2))
    s, r, h = lot3([["AS", "2S"], ["KS", "3S"], ["4S", "5S"], ["6S", "7S"]], ["impasse", "regard_furtif2"])
    throw(s, r, h, "impasse", 1)
    pick(s, "KS")
    throw(s, r, h, "regard_furtif2", 1)
    pick(s, "KS")
    play(h, "AS")
    oks.append(check("impasse : la meme carte bloquee, bloquee gagne", legal(h, 1), ids("3S")))
    s, r, h = lot3([["AS"], ["KS"], ["4S"], ["6S"]], ["impasse"], contract={"type": "misere", "kind": "grande", "declarers": [1]})
    oks.append(check("impasse : jamais un declarant de misere", throw(s, r, h, "impasse", 1).get("error"), "target"))
    # La Renonce
    s, r, h = lot3([["2H", "3H", "4H"], ["AS", "AC", "AD"], ["4S", "3C", "3D"], ["5S", "4C", "4D"]], ["renonce"], ["zero", "miroir2", "kermesse"])
    throw(s, r, h, "renonce")
    before = s.energy[0]
    for led in (("AS", "4S", "5S", "2H"), ("AC", "3C", "4C", "3H"), ("AD", "3D", "4D", "4H")):
        r.game.turn = 1
        play(h, *led)
    oks.append(check("renonce : deux couleurs paient, pas la troisieme", (s.energy[0] - before, len(s.joker_hand[0])), (2, 2)))
    # Le Compte Juste : declarant, ecart, annonce, plis, points
    for decl, delta, told, tricks, won in ((0, 5, 8, 8, 8), (0, 5, 7, 8, 0), (0, -5, 8, 8, 0), (1, -5, 3, 3, 8)):
        s, r, h = lot3([["2S"], ["3S"], ["4S"], ["5S"]], ["compte_juste"])
        r.contract.update({"declarer": decl, "partner": (decl + 2) % 4})
        throw(s, r, h, "compte_juste", told)
        r.game.tricks_won = [tricks, 0, 0, 0]
        r.adjust_deltas([delta, -delta, delta, -delta], r.contract)
        oks.append(check("compte juste %r" % ((decl, delta, told, tricks),), r.score_bonus[0], won))
    s, r, h = lot3([["2S"], ["3S"], ["4S"], ["5S"]], ["compte_juste"])
    oks.append(check("compte juste : pas de 0", throw(s, r, h, "compte_juste", 0).get("error"), "target"))
    # Le Sacrifice
    for trick, want in ((("KS", "AS", "4S", "5S"), (2, 1)), (("KS", "3S", "AS", "5S"), (0, 0)), (("QS", "AS", "4S", "5S"), (0, 0))):
        s, r, h = lot3([[c, "2C"] for c in trick], ["sacrifice"], ["zero"])
        throw(s, r, h, "sacrifice")
        play(h, *trick)
        oks.append(check("sacrifice %s" % (trick,), (s.energy[0] - 3, len(s.joker_hand[0])), want))
    # Brimborion Dore : declare une fois, la donne compte double
    s = J.MatchState([["brimborion_dore2"] * 2, [], [], []], random.Random(1))
    r = J.JokerRules(s)
    s.arm_curses()
    solo = {"type": "solo", "declarer": 0}
    oks.append(check("brimborion2 : deck seul, donne deja doublee refusee, une fois",
                     (s.draw_pile[0], s.declare_double(True), s.declare_double(), s.declare_double()), ([], "pointless", "", "once")))
    oks.append(check("brimborion2 : gains et pertes, cette donne seule",
                     (r.adjust_deltas([-6, 2, 2, 2], solo), r.adjust_deltas([-6, 2, 2, 2], solo)), ([-12, 2, 2, 2], [-6, 2, 2, 2])))
    s.doubling = True
    r.effects.append(J.make_effect("valet_borgne", 0))
    oks.append(check("brimborion2 : la perte retournee n'est pas doublee", r.adjust_deltas([-6, 2, 2, 2], solo)[0], 6))
    s.doubling = True
    s.start_hand()
    oks.append(check("brimborion2 : rendu apres une passe generale", (s.doubling, s.double_used), (False, False)))
    # Le Joueur Fantome (5beb, whist-4-it edf07f7b)
    s, r, h = lot3([["AS"], ["KS"], ["4S"], ["6S"]], ["complice2", "kermesse", "zero"], ["bluff"] * 3)
    oks.append(check("fantome2 : sans lui une defausse paie", s.discard_gain(0, "zero"), 1))
    r.curses = [J.make_effect("joueur_fantome2", 0)]
    oks.append(check("fantome2 : ses defausses ne paient plus, celles des autres si", [s.discard_gain(0, "zero"), s.discard_gain(1, "zero")], [0, 1]))
    oks.append(check("fantome2 : La Consigne non plus, due ou recyclee", [s.discard_gain(0, "consigne"), s._discard_extra(0, "consigne")], [0, 0]))
    r.game.trick_count = 3
    oks.append(check("fantome2 : ni pioche en plus ni pli nul", [r.draw_bonus(0), r.trick_value(0, [(0, ids("AS")[0])])], [0, 1]))
    r.game.trick_count = 0
    throw(s, r, h, "complice2")
    throw(s, r, h, "kermesse")
    oks.append(check("fantome2 : le premier joue est retenu", s.first_cast[0], "complice2"))
    s.end_hand()
    s.start_hand()
    oks.append(check("fantome2 : il revient en plus de la pioche",
                     [s.joker_hand[0].count("complice2"), s.joker_hand[0].count("kermesse"), len(s.joker_hand[0])], [1, 0, 4]))
    oks.append(check("fantome2 : une seule fois", [(s.discard[0] + s.draw_pile[0]).count("complice2"), s.first_cast[0]], [0, ""]))
    s.first_cast[0] = "miroir2"
    s.end_hand()
    s.start_hand()
    oks.append(check("fantome2 : rien s'il a quitte le deck", s.joker_hand[0].count("miroir2"), 0))
    s, r, h = lot3([["AS"], ["KS"], ["4S"], ["6S"]], ["zero", "kermesse"])
    s.spend(0, "zero", free=True)
    s.spend(0, "kermesse")
    oks.append(check("fantome2 : un joker lance gratuitement ne compte pas", s.first_cast[0], "kermesse"))
    s.end_hand()
    s.start_hand()
    oks.append(check("fantome2 : sans le maudit, rien ne revient", len(s.joker_hand[0]) <= J.DRAW_PER_HAND, True))
    # matchs complets
    casts, doubled = {}, 0
    rng = random.Random(27)
    for _ in range(24):
        cfg = jm.random_config(rng)
        cfg["style"], cfg["deck"] = "expert", [j for j in new if J.jrarity(j) != "maudit"] * 2 + ["joueur_fantome2"]
        m = jm.Match(cfg, rng.randrange(1 << 30))
        for _h in range(jm.HANDS_PER_MATCH):
            hand = m.next_hand()
            jm.play_out(hand, J.heuristic_action)
            m.finish(hand)
            for j in hand.state.cast_ids[0]:
                casts[j] = casts.get(j, 0) + 1
        doubled += m.state.double_used
    print("d6eb, lances par le joueur simule :", sorted(casts.items()), "doubles", doubled)
    oks.append(check("d6eb : tous lances en match, sauf l'information seule",
                     (sorted(set(new) - set(casts)), doubled > 0),
                     (["brimborion_dore2", "coup_d_oeil2", "heritage_empoisonne2", "joueur_fantome2"], True)))
    return oks


def balance_1886_tests():
    """Equilibrage 25/12 (whist-4-it lot-jokers-refonte), contre tests/balance_jokers_runner.gd."""
    oks = []
    from agents import joker_expert as X
    new = list(J.BALANCE3_REPLACED.values())
    oks.append(check("1886 : couts", [J.CATALOG[j][2] for j in new], [0, 0, 0, 1, 1, 1, 2, 0, 1]))
    oks.append(check("1886 : anciens remplaces, hors CASTABLE, une regle chacun",
                     (all(j in J.REPLACED for j in J.BALANCE3_REPLACED), [j for j in new if j in J.CASTABLE],
                      [j for j in new if j not in X.RULES and j not in X.BID_PRIORITY]), (True, [], [])))
    # Courant d'Air2
    state, rules, game = combo_state(["courant_d_air2", "courant_d_air2"])
    foes = [s for s in range(4) if rules.is_opponent(0, s)]
    mate = next(s for s in range(1, 4) if s not in foes)
    rules.play(foes[0], "kermesse")
    rules.play(foes[1], "embuscade")
    rules.play(mate, "kermesse")
    state.draw_pile[0] = ["zero"]
    oks.append(check("courant d'air2 : le dernier effet adverse", rules.play(0, "courant_d_air2"), {"blown": "embuscade"}))
    oks.append(check("courant d'air2 : case liberee, le reste en place, rien pioche",
                     ([rules.cases[s][0] is None for s in (foes[1], foes[0], mate)], state.draw_pile[0]), ([True, False, False], ["zero"])))
    rules.effects = [e for e in rules.effects if e.owner != foes[0]]
    rules.play(0, "courant_d_air2")
    oks.append(check("courant d'air2 : un effet fini est ignore, il pioche", state.joker_hand[0], ["courant_d_air2", "courant_d_air2", "zero"]))
    # Feu de Paille3
    state, rules, game = combo_state(["feu_de_paille3"])
    state.draw_pile[0] = ["miroir", "zero", "chope_vide3", "kermesse"]
    cast(state, rules, "feu_de_paille3")
    oks.append(check("feu de paille3 : le prochain sort, le reste ne bouge pas",
                     (state.energy[0], state.joker_hand[0], state.draw_pile[0], state.discard[0]),
                     (5, ["kermesse"], ["miroir", "zero"], ["chope_vide3", "feu_de_paille3"])))
    state, rules, game = combo_state(["feu_de_paille3"])
    state.draw_pile[0] = ["kermesse"]
    oks.append(check("feu de paille3 : aucun sort", state.play_error(0, "feu_de_paille3"), "no_spell_pile"))
    # Poche Interieure3
    state, rules, game = combo_state(["poche_interieure3"])
    state.draw_pile[0] = ["zero", "miroir", "embuscade", "kermesse"]
    cast(state, rules, "poche_interieure3")
    oks.append(check("poche3 : aucun choix refuse", state.choose(0, []), "picks"))
    state.choose(0, [1])
    oks.append(check("poche3 : un en main, les autres jetes", (state.joker_hand[0], state.discard[0], state.draw_pile[0]),
                     (["embuscade"], ["poche_interieure3", "kermesse", "miroir"], ["zero"])))
    # par pli
    state, rules, game = combo_state([])
    foe = next(s for s in range(4) if rules.is_opponent(0, s))
    mate = next(s for s in range(1, 4) if not rules.is_opponent(0, s))
    state.draw_pile[0] = ["zero"] * 9
    rules.play(0, "meche_courte3")
    for w in (foe, mate, foe, foe, foe):
        rules.on_trick_resolved(w, [])
    oks.append(check("meche courte3 : 3 pioches au plus, pas sur le pli du partenaire", (len(state.joker_hand[0]), state.energy[0]), (3, 3)))
    state, rules, game = combo_state([])
    state.draw_pile[0] = ["zero"] * 9
    rules.play(0, "croupier_endormi3")
    for w in (foe, 0, foe, foe):
        rules.on_trick_resolved(w, [])
    oks.append(check("croupier endormi3 : 2 d'affilee, +2 et 2 jokers", (len(state.joker_hand[0]), state.energy[0]), (2, 5)))
    state, rules, game = combo_state([])
    state.draw_pile[0] = ["zero"] * 9
    rules.play(0, "cierge2")
    seen = []
    for _ in range(8):
        rules.on_trick_resolved(foe, [])
        seen.append(state.energy[0])
    oks.append(check("cierge2 : tous les 2 plis, 3 fois", (seen, len(state.joker_hand[0])), ([3, 4, 4, 5, 5, 6, 6, 6], 3)))
    effect = J.make_effect("trouble_fete2", foe)
    c = rules.contract
    owner = next(s for s in range(4) if not J._declares(s, c))
    oks.append(check("trouble-fete2 : seulement contre un contrat adverse",
                     [J.make_effect("trouble_fete2", s).pointless(rules) == J._declares(s, c) for s in range(4)], [True] * 4))
    state.draw_pile[owner] = ["zero"] * 3
    state.joker_hand[owner], before = [], state.energy[owner]
    effect = J.make_effect("trouble_fete2", owner)
    ally = next(s for s in range(4) if s != owner and not rules.is_opponent(owner, s))
    for w in (owner, ally, next(s for s in range(4) if rules.is_opponent(owner, s)), owner, owner):
        effect.on_trick_resolved(w, [], rules)
    oks.append(check("trouble-fete2 : son camp, 3 max, un joker au 3e", (state.energy[owner] - before, state.joker_hand[owner]), (3, ["zero"])))
    state, rules, game = combo_state([])
    rules.play(0, "cartes_sur_table2")
    oks.append(check("cartes sur table2 : +2, main montree", (state.energy[0], rules.contract.get("exposed")), (5, [0])))
    return oks


def combo_state(hand0=()):
    state, rules, game = setup()
    state.joker_hand[0] = list(hand0)
    state.energy[0] = 3
    return state, rules, game


def cast(state, rules, jid, seat=0):
    played = rules.play(seat, jid)
    if not played.get("error"):
        J.spend(state, seat, jid, played)
    return played


def combo_tests():
    """Synergies 04a-04c (empreinte 6483), contre joker_effects.gd / match_state.gd."""
    oks = []
    from agents import joker_expert as X
    oks.append(check("55e9 : Double Valet a 2", J.jcost("double_valet"), 2))
    oks.append(check("04c : CASTABLE inchange", len(J.CASTABLE), 7))
    # Bal des Valets : au-dessus de l'As, jamais d'un atout, faible sous inversion
    state, rules, game = combo_state()
    rules.effects.append(J.make_effect("bal_des_valets", 0))
    plays = [(1, card(H, 14)), (2, card(H, 2)), (3, card(H, 3)), (0, card(H, 11))]
    oks.append(check("bal : mon Valet bat l'As", rules.trick_winner(plays, H, S), 0))
    plays2 = [(1, card(H, 14)), (2, card(S, 2)), (3, card(H, 3)), (0, card(H, 11))]
    oks.append(check("bal : l'atout bat mon Valet", rules.trick_winner(plays2, H, S), 2))
    plays3 = [(0, card(H, 11)), (1, card(H, 14)), (2, card(H, 2)), (3, card(H, 3))]
    oks.append(check("bal : en entame aussi", rules.trick_winner(plays3, H, S), 0))
    rules.effects.append(J.make_effect("inversion", 1))
    oks.append(check("bal + inversion : le plus faible gagne", rules.trick_winner(plays, H, S), 2))
    other = [(1, card(H, 14)), (2, card(H, 11)), (3, card(H, 3)), (0, card(H, 2))]
    rules.effects.pop()
    oks.append(check("bal : le Valet d'un autre reste un Valet", rules.trick_winner(other, H, S), 1))
    # Beau Valet
    state, rules, game = combo_state()
    rules.effects.append(J.make_effect("beau_valet", 0))
    state.energy[0] = 0
    rules.on_trick_resolved(0, [(0, card(H, 11)), (1, card(H, 2))])
    oks.append(check("beau valet : +1 sur un pli gagne au Valet", state.energy[0], 1))
    rules.on_trick_resolved(0, [(0, card(H, 12)), (1, card(H, 2))])
    rules.on_trick_resolved(1, [(0, card(D, 11)), (1, card(D, 12))])
    oks.append(check("beau valet : rien sinon", state.energy[0], 1))
    # Complice : pas de case, retire au paiement, reste s'il paie un joker a 0
    state, rules, game = combo_state(["complice", "ardoise", "kermesse", "kermesse"])
    cast(state, rules, "complice")
    oks.append(check("complice : aucune case", rules.free_case(0), 0))
    oks.append(check("complice : kermesse a 1", state.cost_of(0, "kermesse"), 1))
    cast(state, rules, "ardoise")
    oks.append(check("complice : survit a un joker a 0", state.cost_of(0, "kermesse"), 1))
    state.energy[0] = 3
    cast(state, rules, "kermesse")
    oks.append(check("complice : paye 1", state.energy[0], 2))
    oks.append(check("complice : parti apres paiement", state.cost_of(0, "kermesse"), 2))
    # Valet de Chambre
    state, rules, game = combo_state(["valet_de_chambre", "bal_des_valets"])
    cast(state, rules, "valet_de_chambre")
    oks.append(check("valet de chambre : famille a 0", state.cost_of(0, "bal_des_valets"), 0))
    oks.append(check("valet de chambre : hors famille", state.cost_of(0, "kermesse"), 2))
    cast(state, rules, "bal_des_valets")
    oks.append(check("valet de chambre : consomme", state.cost_of(0, "double_valet"), 2))  # 55e9
    # Feu de Paille, Addition
    state, rules, game = combo_state(["feu_de_paille", "addition"])
    state.played_this_hand[0] = 2
    cast(state, rules, "addition")
    oks.append(check("addition : +2 par joker deja joue", rules.score_bonus[0], 4))
    cast(state, rules, "feu_de_paille")
    oks.append(check("feu : +2 par energie", (rules.score_bonus[0], state.energy[0]), (8, 0)))
    state, rules, game = combo_state(["feu_de_paille"])
    state.energy[0] = 0
    oks.append(check("feu : sans energie, injouable", state.play_error(0, "feu_de_paille"), "pointless"))
    # Ardoise, Boite : ouverture de la donne suivante
    state, rules, game = combo_state(["ardoise"])
    cast(state, rules, "ardoise")
    oks.append(check("ardoise : +2 maintenant", state.energy[0], 5))
    state.end_hand()
    rules.new_hand(None, None)
    state.start_hand()
    oks.append(check("ardoise : -2 ensuite, dette soldee", (state.energy[0], state.debts[0]), (1, 0)))
    state, rules, game = combo_state()
    rules.effects.append(J.make_effect("boite_d_allumettes", 0))
    state.energy[0] = 2
    rules.adjust_deltas([0, 0, 0, 0], rules.contract)
    state.end_hand()
    rules.new_hand(None, None)
    state.start_hand()
    oks.append(check("boite : 3 + 2 reportes", state.energy[0], 5))
    state, rules, game = combo_state()
    rules.effects.append(J.make_effect("boite_d_allumettes", 0))
    state.energy[0] = 5
    rules.adjust_deltas([0, 0, 0, 0], rules.contract)
    state.end_hand()
    rules.new_hand(None, None)
    state.start_hand()
    oks.append(check("boite : plafond 6", (state.energy[0], state.carried[0]), (6, 0)))
    # Poche Interieure
    state, rules, game = combo_state(["zero", "kermesse", "chope_vide"])
    rules.effects.append(J.make_effect("poche_interieure", 0))
    rules.adjust_deltas([0, 0, 0, 0], rules.contract)
    state.end_hand()
    oks.append(check("poche : garde le plus cher", state.joker_hand[0], ["kermesse"]))
    oks.append(check("poche : le reste defausse", sorted(state.discard[0]), ["chope_vide", "zero"]))
    # Refrain
    state, rules, game = combo_state(["courant_d_air", "refrain", "pourboire"])
    state.play_error(0, "refrain")
    oks.append(check("refrain : sans sort, injouable", state.play_error(0, "refrain"), "pointless"))
    cast(state, rules, "pourboire")
    oks.append(check("dernier sort", state.last_spell[0], "pourboire"))
    cast(state, rules, "refrain")
    oks.append(check("refrain : le sort revient", "pourboire" in state.joker_hand[0] and "pourboire" not in state.discard[0], True))
    oks.append(check("refrain : il coute 0", state.cost_of(0, "pourboire"), 0))
    cast(state, rules, "pourboire")
    oks.append(check("refrain : remise partie", state.cost_of(0, "pourboire"), 1))
    # Verre de Trop : chaque 3e joker pioche
    state, rules, game = combo_state(["verre_de_trop", "ardoise", "complice"])
    state.draw_pile[0] = ["zero"]
    cast(state, rules, "verre_de_trop")
    cast(state, rules, "ardoise")
    oks.append(check("verre : pas au 2e", state.joker_hand[0], ["complice"]))
    cast(state, rules, "complice")
    oks.append(check("verre : pioche au 3e", state.joker_hand[0], ["zero"]))
    # Consigne, Cendrier
    state, rules, game = combo_state(["consigne"])
    oks.append(check("consigne : +2 sans le +1", state.discard_gain(0, "consigne"), 2))
    state.to_discard[0] = 1
    oks.append(check("consigne : +2 meme due", state.discard_gain(0, "consigne"), 2))
    state, rules, game = combo_state(["cendrier", "zero"])
    rules.effects.append(J.make_effect("cendrier", 0))
    oks.append(check("cendrier : +1 de plus", state.discard_gain(0, "zero"), 2))
    state.to_discard[0] = 1
    oks.append(check("cendrier : +1 meme due", state.discard_gain(0, "zero"), 1))
    state.dry_hand = True
    oks.append(check("sans allumettes : rien", state.discard_gain(0, "zero"), 0))
    state, rules, game = combo_state(["consigne", "zero"])
    state.must_discard(0, 1)
    oks.append(check("joueur : defausse due sur la Consigne", (state.joker_hand[0], state.energy[0]), (["zero"], 5)))
    v = {"joker_hand": ["refrain", "silence_du_cercle"], "energy": 0}
    oks.append(check("ardoise : la boucle Refrain finance un joker a 3", X._ardoise(v)[0], X.YES))
    v = {"joker_hand": ["silence_du_cercle"], "energy": 0}
    oks.append(check("ardoise : sans Refrain, 2 de trop peu", X._ardoise(v)[0], X.NO))
    # Faveurs et Chaleur, seulement avec la config
    state, rules, game = combo_state()
    state.suspicion = 6
    state.draw_pile[0] = ["zero"] * 8
    state.end_hand()
    state.start_hand()
    oks.append(check("sans heat : rien ne change", (state.energy[0], len(state.joker_hand[0])), (3, 3)))
    state.end_hand()
    state.draw_pile[0] = ["zero"] * 8
    state.heat, state.run_energy, state.run_draws = True, 1, 1
    state.start_hand()
    oks.append(check("heat + faveurs : +2 energie, +2 jokers", (state.energy[0], len(state.joker_hand[0])), (5, 5)))
    # 177e : fenetre de priorite
    state, rules, game = combo_state(["courant_d_air"])
    rules.priority = True
    state.joker_hand[3] = ["pourboire"]
    state.energy[3] = 3
    game.turn = 1
    oks.append(check("fenetre : passe sans reponse, va au siege qui peut", rules.priority_seat(), 3))
    rules.pass_window(3)
    oks.append(check("fenetre : puis le joueur", rules.priority_seat(), 0))
    rules.cast_seen(3)
    oks.append(check("fenetre : un joker la rouvre apres le lanceur", (rules.priority_seat(), rules.priority_from), (0, 0)))
    oks.append(check("fenetre : sort hors de sa priorite refuse", rules.turn_error("pourboire", 3), "turn"))
    oks.append(check("timing", [J.timing(j) for j in ("faux_pas", "zero", "bluff", "consigne", "pourboire")],
                     ["turn", "card", "bidding", "none", "trick_start"]))
    # 177e : reworks
    state, rules, game = setup()
    rules.trick_winners = [1]
    game.tricks_won[:] = [0, 1, 0, 0]
    oks.append(check("pli refile 2 : vise le dernier gagnant", J.make_effect("pli_refile2", 0).accepts_target(3, rules), False))
    oks.append(check("pli refile 2 : vole", (rules.play(0, "pli_refile2", 1), game.tricks_won[:2]), ({"to": 0}, [1, 0])))
    state, rules, game = setup()
    game.turn = 1
    oks.append(check("faux depart 2 : entame deplacee", (rules.play(0, "faux_depart2", 3), game.turn), ({}, 3)))
    # 7c98 : un passif du joueur agit une fois pose, celui d'un bot des la pioche
    pose = J.MatchState([["consigne", "zero"], ["consigne"], [], []], random.Random(1))
    pose.pose = True
    pose.rules = J.JokerRules(pose, random.Random(2))
    pose.start_hand()
    oks.append(check("pose : passif du joueur inactif en main, bot arme", (pose.rules.armed(0, "consigne"), pose.rules.armed(1, "consigne")), (False, True)))
    energy = pose.energy[0]
    oks.append(check("pose : en main, sa defausse paie comme tout joker", pose.discard_gain(0, "cendrier" if "cendrier" in pose.joker_hand[0] else "zero"), 1))
    played = pose.played_this_hand[0]
    pose.pose_passives()
    oks.append(check("pose : gratuit, hors main, arme, jamais compte", (pose.rules.armed(0, "consigne"), "consigne" in pose.joker_hand[0], "consigne" in pose.discard[0], pose.energy[0] - energy, pose.played_this_hand[0] - played), (True, False, True, 0, 0)))
    oks.append(check("pose : un bot ne pose pas", pose.arms_on_draw(1), True))
    # 61ef (Synergies 08-09)
    state, rules, game = setup()
    effect = J.make_effect("vieille_habitude", 0)
    energy = state.energy[0]
    effect.on_joker_paid(0, "zero", rules)
    oks.append(check("vieille habitude : joker sans chaleur ignore", state.energy[0], energy))
    effect.on_joker_paid(0, "main_de_fer", rules)
    effect.on_joker_paid(0, "main_de_fer", rules)
    oks.append(check("vieille habitude : 1 energie, une seule fois", state.energy[0], energy + 1))
    state, rules, game = setup()
    state.suspicion = 5
    score = list(rules.score_bonus)
    oks.append(check("pot commun : vide la chaleur", (J.make_effect("pot_commun", 0).on_play(rules), state.suspicion, rules.score_bonus[0] - score[0]), ({}, 0, 5)))
    state, rules, game = setup()
    effect = J.make_effect("trouble_fete", 1)
    energy = state.energy[1]
    for _ in range(5):
        effect.on_trick_resolved(1, [], rules)
    oks.append(check("trouble-fete : 3 energies max", state.energy[1] - energy, 3))
    state, rules, game = setup()
    state.debts[3] = 0
    J.make_effect("mauvais_perdant", 3).on_hand_scored([0, 0, 0, -4], rules)
    oks.append(check("mauvais perdant : +2 a la donne suivante", state.debts[3], -2))
    state, rules, game = setup()
    effect = J.make_effect("cierge", 2)
    energy = state.energy[2]
    rules.trick_winners = [0] * (rules.hand_tricks() - 1)
    effect.on_trick_resolved(0, [], rules)
    rules.trick_winners.append(0)
    effect.on_trick_resolved(0, [], rules)
    oks.append(check("cierge : rien apres le dernier pli", state.energy[2] - energy, 1))
    state.energy[2] = 3
    score = rules.score_bonus[2]
    effect.on_hand_end(rules)
    oks.append(check("cierge : -2 par energie restante", rules.score_bonus[2] - score, -6))
    patron = J.MatchState([["patron", "zero", "traitre", "borgne", "miroir", "cameleon", "embuscade"], [], [], []], random.Random(1))
    patron.rules = J.JokerRules(patron, random.Random(2))
    patron.arm_curses()
    patron.start_hand()
    oks.append(check("patron : pioche 5, en remet 2 sous la pioche", (len(patron.joker_hand[0]), len(patron.draw_pile[0]), patron.discard[0], patron.to_discard[0]), (3, 3, [], 0)))
    oks.append(check("boss : deck de combos sous Chaleur seulement", (J.boss_deck("baronne", True)[4], J.boss_deck("baronne", False)[4], J.boss_deck("moine", True) == J.BOSS_DECKS["moine"]), ("complice", "inversion", True)))
    state, rules, game = setup()
    state.joker_hand[1] = ["consigne", "zero", "kermesse"]
    oks.append(check("defausse de bot : la consigne d'abord", state._bot_discard(1), "consigne"))
    state.joker_hand[1] = ["kermesse", "ardoise", "zero"]
    oks.append(check("defausse de bot : jamais un joker de combo", state._bot_discard(1), "zero"))
    state, rules, game = setup()
    state.joker_hand[1] = ["ardoise", "kermesse"]
    state.energy[1] = 0
    oks.append(check("combo : ardoise seulement si l'energie manque", J.combo_wants("ardoise", 1, rules, state),
                     J._planned_cost(1, rules, state) > 0))
    state.last_spell[1] = "coup_de_vent"
    oks.append(check("combo : refrain sur un sort qui vaut la peine", J.combo_wants("refrain", 1, rules, state), True))
    state.discard[1] = ["zero"]
    oks.append(check("combo : pas de peche sur un joker quelconque", J.combo_wants("la_peche", 1, rules, state), False))
    # Faux Depart sur l'entame d'un Trou : le contrat se fixe a la premiere carte du bouche-trou
    from agents import expert_bot
    from engine.trou import new_trou_deal
    for lead in (0, 2, 3):
        hands = [list(range(52))[i::4] for i in range(4)]
        trou = new_trou_deal(hands, 0, 1, hands[1][0], 1)
        trou.set_public_context(0)
        trou.turn = lead
        fixed = None
        while not trou.done:
            seat = trou.turn
            pending = trou.trou_pending()
            mask = trou.legal_action_mask(seat)
            pick = expert_bot.choose_card(trou, seat)
            pick = pick if mask[pick] else mask.index(True)
            trou.step(seat, pick)
            if pending and not trou.trou_pending():
                fixed = (seat, trou.trump_suit, trou.level in (8, 9))
        pointless_game = new_trou_deal([list(range(52))[i::4] for i in range(4)], 0, 1, hands[1][0], 1)
        pointless_rules = type("R", (), {"game": pointless_game})()
        oks.append(check(f"faux depart interdit sur l'entame du Trou ({lead})", J.make_effect("faux_depart2", 0).pointless(pointless_rules), True))
        oks.append(check(f"trou, entame deplacee sur {lead}", (fixed[0], fixed[2], sum(trou.tricks_won)), (1, True, 13)))
    state, rules, game = setup()
    oks.append(check("contrat facile : declarant exclu", (J.easy_contract(0, rules.contract), J.easy_contract(1, rules.contract)), (False, True)))
    oks.append(check("contrat facile : niveau 10 exclu", J.easy_contract(1, dict(rules.contract, level=10)), False))
    oks.append(check("contrat facile : misere exclue", J.easy_contract(1, {"type": "misere", "declarers": [0]}), False))
    rules.effects.append(J.make_effect("la_tournee2", 1))
    oks.append(check("la tournee 2 : atout d'abord", rules.legal_cards([card(H, 14), card(S, 2), card(S, 5)], None, 0), [card(S, 5)]))
    oks.append(check("la tournee 2 : defenseur libre", len(rules.legal_cards([card(H, 14), card(S, 2)], None, 3)), 2))
    state, rules, game = setup()
    rules.scorer = lambda g, c: [g.tricks_won[0] + g.tricks_won[2] - 8] * 1 + [0, 0, 0]
    game.tricks_won[:] = [4, 5, 0, 4]
    rules.effects.append(J.make_effect("cadeau_empoisonne2", 1))
    oks.append(check("cadeau 2 : deux plis de moins, moitie de la perte", rules.adjust_deltas([0, 0, 0, 0], rules.contract), [-2, 3, 0, 0]))
    oks.append(check("cadeau 2 : plis restaures", game.tricks_won, [4, 5, 0, 4]))
    state, rules, game = setup()
    state.draw_pile[0] = ["chope_vide2", "chope_vide2"]
    state.draw_jokers(0, 2)
    rules.adjust_deltas([0, 0, 0, 0], rules.contract)
    oks.append(check("chope vide 2 : ses copies ne comptent pas", state.next_hand_draws[0], 2))
    # 177e : matchs complets sous fenetre, regles lues par le joueur simule
    import engine.joker_match as jm
    casts = {}
    rng = random.Random(5)
    for _ in range(12):
        cfg = jm.random_config(rng)
        cfg["style"] = "expert"
        cfg["deck"] = cfg["deck"] + ["faux_depart2", "pli_refile2", "la_tournee2", "cadeau_empoisonne2", "coeur_de_zinneke2", "manche_truquee"]
        m = jm.Match(cfg, rng.randrange(1 << 30))
        for _h in range(jm.HANDS_PER_MATCH):
            hand = m.next_hand()
            jm.play_out(hand, J.heuristic_action)
            m.finish(hand)
            for j in hand.state.cast_ids[0]:
                casts[J.base_id(j)] = casts.get(J.base_id(j), 0) + 1
    rng = random.Random(101041615)  # Faux Depart joue hors fenetre : la carte partait du mauvais siege
    hand = jm.Match(jm.random_config(rng), rng.randrange(1 << 30)).next_hand()
    jm.play_out(hand, J.never_action)
    oks.append(check("faux depart hors fenetre : la donne va au bout", hand.game.done, True))
    print("lances par le joueur simule :", sorted(casts.items()))
    oks.append(check("matchs sous fenetre : le joueur lance", sum(casts.values()) > 0, True))
    # Joueur simule : une regle par joker lancable
    missing = [j for j in ("beau_valet", "bal_des_valets", "valet_de_chambre", "feu_de_paille", "ardoise", "addition",
                       "complice", "verre_de_trop", "refrain") if j not in X.RULES]
    oks.append(check("regles du joueur simule : les 9 lancables", missing, []))
    return oks


if __name__ == "__main__":
    main()
