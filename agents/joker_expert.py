"""Decideur HYBRIDE des jokers (demande utilisateur 2026-10-16, via
whist-4-it-02 : « un hybride fiable comme l'ExpertBot ») -- A PORTER A
L'IDENTIQUE en GDScript (roguelike/joker_expert.gd), verifie decision par
decision par godot_export/joker_expert_cases.json.

Une REGLE explicite par joker (quand le lancer, sur quelle cible) ; le
reseau jokers (scripts/train_jokers.py) ne departage que les cas que les
regles laissent OUVERTS. Couvre toutes les decisions a jokers de tous les
sieges :
  * bots (sieges 1-3) : tour de pli, jokers CASTABLE -> `bot_action` ;
  * joueur simule (siege 0, style "expert") : tour de pli (pli, sort,
    piege, aura) -> `player_trick_casts`, enchere -> `player_bid_casts`.
Le jeu de la carte reste l'ExpertBot. Deterministe.

Verdict d'une regle : OUI (lancer), NON (jamais ici), OUVERT_OUI / OUVERT_NON
(le reseau decide ; sans reseau -- empreinte perimee -- la valeur par defaut).
Bots : s'il y a des OUI, le premier dans BOT_PRIORITY ; sinon, s'il y a des
OUVERT, argmax des logits sur {aucun cast} + OUVERT (sans reseau : le
premier OUVERT_OUI dans BOT_PRIORITY, sinon aucun) ; sinon aucun cast.

Toutes les regles lisent une VUE (`view`) calculee depuis l'etat de la donne
avec les seules notions suivantes (memes definitions que joker_obs.py) :
camp = JokerRules.is_opponent ; meilleur actuel = rules.trick_winner(plis,
demandee, rules.trick_trump()) ; « gagnerait » = meme calcul avec la carte
ajoutee. Cartes : suit*13+rank (rank 0 = 2 ... 12 = As), couleurs ♥♦♣♠.
"""

from engine.cards import NUM_PLAYERS, suit_of, rank_of, legal_plays
from engine import jokers as J
from engine.misere import MISERE_MAX_TRICKS

JOKER_EXPERT_VERSION = 4  # 09/11 : regles JOUEUR de 5 jokers revues (Python seulement, version inchangee) ; a76f (06/11) : + regles JOUEUR des 12 jokers Dominion, Python seulement (joker_expert.gd ne porte que les bots) -> version inchangee ; 4 4 (03/11) : 3 cas tranches par search_joker_rules (run 41585901856) ; 3 (177e) : regles relues pour la fenetre avant le pli ; 2 : 2 (30/10) : garde-fou Oeil, Pot-de-Vin reserve aux mains de misere hors piccolo

YES, NO, OPEN_YES, OPEN_NO = "oui", "non", "ouvert_oui", "ouvert_non"
OPEN = (OPEN_YES, OPEN_NO)

JACK, QUEEN, KING, ACE = 9, 10, 11, 12

# Ordre de priorite (premier = lance d'abord). Le plus cher / le plus
# decisif d'abord pour ne pas gaspiller l'energie sur un petit joker.
BOT_PRIORITY = ["inversion", "coup_de_vent", "coup_du_chapeau", "kermesse", "embuscade", "faux_pas", "main_lourde"]
PLAYER_PRIORITY = [
    # remises et energie d'abord, sorts / pieges / auras decisifs, cartes de pli, le reste, les points de fin de tour
    # a76f : moteur Dominion en tete -- energie (Village/Marche), puis le doubleur avant le sort qu'il double,
    # les pioches, enfin ce qui trie la pioche (n'agit que sur les pioches suivantes)
    # 25/12 : Complice2 en tete, sa regle ne dit oui que si un sort utile reste payable apres lui (L'Addition, Chope Vide)
    "complice2", "chope_vide3", "addition3", "sacrifice", "addition2", "ardoise2", "tournee_generale2", "valet_de_chambre2", "cendrier2",
    "feu_de_paille3", "courant_d_air2", "poche_interieure3", "feu_de_paille2", "consigne2", "vieille_habitude2", "mauvais_perdant2", "poche_interieure2", "la_peche2", "beau_valet2", "fumee_de_pipe2",
    "complice", "valet_de_chambre", "ardoise", "verre_de_trop", "refrain",
    "main_de_fer", "horloge_arretee", "valet_borgne", "inversion", "brouillard_de_la_senne", "remonte_pli", "la_peche", "pli_refile2",
    "coup_de_vent",
    "manche_truquee", "gueule_de_bois", "dette_de_jeu", "lune_noire", "bal_des_valets", "beau_valet", "coup_du_chapeau", "kermesse",
    "treizieme_carte", "carte_maitresse", "regard_furtif2", "impasse", "renonce", "coeur_de_zinneke3", "coeur_de_zinneke2", "silence_du_cercle", "embuscade", "collet", "fausse_piste", "faux_pas",
    "cierge2", "meche_courte3", "trouble_fete2", "croupier_endormi3", "croupier_endormi2", "contre_espionnage2", "contre_espionnage", "fumee_de_pipe", "tournee_generale", "echange_de_manche",
    "defausse_discrete", "la_tournee2", "cadeau_empoisonne2", "meche_courte", "meche_courte2", "defausse_discrete2",
    "faux_depart2",
    "borgne", "double_valet", "cameleon", "atout_errant", "atout_errant2", "traitre", "zero", "miroir2", "miroir",
    "courant_d_air", "main_lourde", "pourboire2", "pourboire", "regard_furtif", "livre_de_comptes",
    "trouble_fete", "cierge", "addition", "pot_commun", "feu_de_paille", "croupier_endormi4",
]
BID_PRIORITY = ["pot_de_vin", "rachat", "bluff", "compte_juste", "cartes_sur_table3", "cartes_sur_table2", "cartes_sur_table", "coup_d_oeil2", "coup_d_oeil"]


# --- vue ---------------------------------------------------------------------

def contract_key(c):
    """Cle de contrat fine (stats, rentabilite) : emballage / solo / trou /
    piccolo / petite_misere / grande_misere / misere_etalee."""
    if c["type"] != "misere":
        return c["type"]
    return {"piccolo": "piccolo", "petite": "petite_misere", "grande": "grande_misere",
            "etalee": "misere_etalee"}.get(c.get("kind"), "misere")


def declarer_side(c):
    side = set(c.get("declarers") or [c["declarer"]])
    if c.get("partner") is not None and c.get("partner", -1) >= 0:
        side.add(c["partner"])
    return side


def masters(hand, me):
    """Mes cartes hors atout, As exclu, les plus fortes restantes de leur couleur d'apres les cartes deja
    tombees et ma main (rien de cache)."""
    g = hand.game
    seen = {c for i, c in enumerate(g.play_order) if i not in hand.joker_play_idx} | set(g.hands[me])
    return [c for c in g.hands[me] if suit_of(c) != g.trump_suit and rank_of(c) != ACE
            and all(h in seen for h in range(c + 1, suit_of(c) * 13 + ACE + 1))]


def forks(hand, me):
    """L'Impasse : les Rois hors atout, ni en main ni tombes, dont je tiens l'As."""
    g = hand.game
    seen = {c for i, c in enumerate(g.play_order) if i not in hand.joker_play_idx} | set(g.hands[me])
    return [c - 1 for c in g.hands[me] if rank_of(c) == ACE and suit_of(c) != g.trump_suit and c - 1 not in seen]


def view(hand, me):
    """Tout ce que lisent les regles, pour le siege `me` a son tour de pli
    (avant sa carte)."""
    g, rules, state, c = hand.game, hand.rules, hand.state, hand.contract
    trick = list(g.current_trick)
    led = suit_of(trick[0][1]) if trick else None
    eff = rules.trick_trump()
    my = list(g.hands[me])
    legal = rules.legal_cards(my, led, me) if trick else list(my)
    side = declarer_side(c)
    misere = c["type"] == "misere"
    v = {
        "me": me, "trick_count": g.trick_count, "remaining": rules.hand_tricks() - g.trick_count,
        "position": len(trick), "led": led, "trump": g.trump_suit, "eff_trump": eff,
        "contract": contract_key(c), "misere": misere, "level": (MISERE_MAX_TRICKS[c["kind"]] if misere else (c.get("level") or getattr(g, "level", 0) or 0)),
        "declares": me in side, "misere_declarer": misere and me in (c.get("declarers") or []),
        "hand": my, "legal": legal, "energy": state.energy[me], "suspicion": state.suspicion,
        "joker_hand": list(state.joker_hand[me]), "piles": len(state.draw_pile[me]) + len(state.discard[me]),
        "discard_top": state.discard[me][-1] if state.discard[me] else "",
        "discard_wanted": [j for j in state.discard[me] if not state.bot_spares(me, j)],
        "tricks_won": list(g.tricks_won), "declarer_tricks": sum(g.tricks_won[s] for s in side),
        "my_tricks": g.tricks_won[me], "masters": masters(hand, me), "forks": forks(hand, me),
        "opponents": [s for s in range(NUM_PLAYERS) if rules.is_opponent(me, s)],
        "friends": [s for s in range(NUM_PLAYERS) if s != me and not rules.is_opponent(me, s)],
        "side": sorted(side),
        "armed": sorted(e.id for e in rules.effects if e.owner == me and not e.spent),
        "played": state.played_this_hand[me], "last_spell": state.last_spell[me],
        # a76f : pioche / dette / ce que La Consigne2 jetterait (MatchState.bot_picks)
        "draw_n": len(state.draw_pile[me]), "debt": state.debts[me],
        "spares": [j for j in state.joker_hand[me] if state.bot_spares(me, j)],
        "enemy_jokers": sum(len(state.joker_hand[s]) for s in range(NUM_PLAYERS) if rules.is_opponent(me, s)),
        "eye": getattr(hand, "eye", "") if me == J.PLAYER else "",
        "best_seat": None, "best_card": None, "best_friendly": False, "enemy_ruff_best": False,
        "can_win_now": False, "forced_win": False, "wins_with": {},
        "leader": trick[0][0] if trick else g.turn, "last_winner": rules.trick_winners[-1] if rules.trick_winners else -1,
    }
    v["leads"] = v["leader"] == me
    v["copies"] = []  # Miroir2 : (indice, rang, gagnerait) des cartes du pli precedent copiables
    if trick and any(J.base_id(j) == "miroir2" for j in state.joker_hand[me]):
        v["copies"] = [(i, rank_of(rules.last_plays[i][1]), rules.trick_winner(trick + [(me, rules.last_plays[i][1])], led, eff) == me)
                       for i in J.Miroir2.copies(rules.last_plays, led, my)]
    # 65a7 : declarants de misere adverses (La Tournee, Cadeau Empoisonne) ; Tournee = pas encore joue ce pli
    v["misere_opponents"] = [s for s in range(NUM_PLAYERS) if J.misere_opponent(me, s, rules)]
    played = {s for s, _c in trick}
    # 8f41 : La Tournee dure la donne -> d'abord un declarant qui n'a pas encore joue ce pli
    v["tournee_target"] = next((s for s in v["misere_opponents"] if s not in played),
                               v["misere_opponents"][0] if v["misere_opponents"] else -1)
    if trick:
        best = rules.trick_winner(trick, led, eff)
        bc = [cd for s, cd in trick if s == best][0]
        v["best_seat"], v["best_card"] = best, bc
        v["best_friendly"] = not rules.is_opponent(me, best)
        v["enemy_ruff_best"] = (rules.is_opponent(me, best) and eff is not None and led != eff and suit_of(bc) == eff)
        wins = [rules.trick_winner(trick + [(me, x)], led, eff) == me for x in legal]
        v["can_win_now"] = any(wins)
        v["forced_win"] = bool(wins) and all(wins)
        # cartes de joker hypothetiques (Cameleon V depuis 6c54, Double Valet V, Borgne As de la demandee,
        # Atout Errant 2 d'atout) : gagneraient-elles le pli tel quel ?
        hyp = {"cameleon": led * 13 + JACK, "double_valet": led * 13 + JACK, "borgne": led * 13 + ACE}
        if eff is not None:
            hyp["atout_errant"] = eff * 13 + 0
        v["wins_with"] = {k: rules.trick_winner(trick + [(me, x)], led, eff) == me for k, x in hyp.items()}
        if eff is not None and led != eff:  # Manche Truquee : ma meilleure carte legale comptee atout
            top = max(legal, key=rank_of)
            trumps = [rank_of(cd) for s, cd in trick if suit_of(cd) == eff]
            v["truquee_wins"] = all(rank_of(top) > r for r in trumps) and not v["best_friendly"]
        # Traitre (pli inverse : la plus faible de la demandee gagne, ma carte ne concourt pas)
        # 0e9a : si quelqu'un a coupe, le plus faible atout gagne
        weak = eff if eff is not None and any(suit_of(cd) == eff for s, cd in trick) else led
        lows = [(rank_of(cd), s) for s, cd in trick if suit_of(cd) == weak]
        v["inverted_winner"] = min(lows)[1] if lows else trick[0][0]
    v["faux_pas_wants"] = eff is not None and J.make_effect("faux_pas", me).bot_wants(rules)
    v["merged_trumps"] = sum(1 for x in my if eff is not None and J.BLACK_TWIN.get(suit_of(x), suit_of(x)) == J.BLACK_TWIN.get(eff, eff))
    return v


def _count(v, pred):
    return sum(1 for x in v["hand"] if pred(x))


def aces(v):
    return _count(v, lambda x: rank_of(x) == ACE)


def faces(v):
    return _count(v, lambda x: rank_of(x) in J.FACE_RANKS)


def trumps(v):
    return 0 if v["trump"] is None else _count(v, lambda x: suit_of(x) == v["trump"])


def honours(v):
    """As + roi + atouts maitres (D/V d'atout) : la force du siege."""
    t = v["trump"]
    return _count(v, lambda x: rank_of(x) >= KING or (t is not None and suit_of(x) == t and rank_of(x) >= JACK))


def want_trick(v):
    return not v["misere"]


def owned(v, jid):
    return jid in v["armed"]


def spare_energy(v, jid):
    return v["energy"] - J.jcost(jid)


def hopeless_declarer(v):
    """Camp declarant hors misere qui ne peut plus faire son contrat."""
    return not v["misere"] and v["declares"] and v["level"] - v["declarer_tricks"] > v["remaining"]


def contract_made(v):
    return not v["misere"] and v["level"] > 0 and v["declarer_tricks"] >= v["level"]


# --- regles : tour de pli -------------------------------------------------------
# chaque regle -> (verdict, id_regle) ; id_regle = "<joker>:<cas>"

# Cas fermes (OUI/NON) des bots rendus OUVERTS (le reseau decide) : diagnostic
# (scripts/audit_joker_*.py) ; vide en production.
SOFTEN = set()
# Cas forces (scripts/search_joker_rules.py, recherche sur le score de match) :
# "joker:cas" -> YES ou NO, remplace le verdict de la regle ; vide en production.
FORCE = {}
# 09/11 (conseil) : idem pour le JOUEUR seul (scripts/search_player_rules.py) ; vide en production.
PLAYER_FORCE = {}
# Diagnostic : si dict, player_trick_choice y compte {id_regle: [vus, lances]}.
PLAYER_TRACE = None


# 10/11 : inversions GARDEES par la recherche joueur x10 (run 42715037631, confirmation sur
# 8000 matchs neufs) : main_lourde:pioche +0.40 +- 0.18 (2182 touches), dette_de_jeu:pas_sur
# +0.04 +- 0.02 (111 touches). JOUEUR seul, bots inchanges (pas de port Godot).
PLAYER_KEPT = {"main_lourde:pioche": YES, "dette_de_jeu:pas_sur": YES}


def player_rule(v, jid):
    verdict, rid = rule(v, jid)
    return PLAYER_FORCE.get(rid, PLAYER_KEPT.get(rid, verdict)), rid


def rule(v, jid):
    r = RULES.get(J.base_id(jid))
    if r is None:
        return NO, J.base_id(jid) + ":sans_regle"
    verdict, case = r(v)
    rid = "%s:%s" % (J.base_id(jid), case)
    if rid in FORCE:
        return FORCE[rid], rid
    if verdict in (YES, NO) and (rid in SOFTEN or "*" in SOFTEN):
        verdict = OPEN_YES if verdict == YES else OPEN_NO
    return verdict, rid


def _coup_de_vent(v):
    # l'atout adverse bat le pli alors que sans atout un ami ou moi le gagnerait
    if not v["enemy_ruff_best"] or v["misere"]:
        return NO, "pas_de_coupe_adverse"
    if v["position"] == 0:
        return NO, "entame"
    return YES, "annule_la_coupe"


def _main_lourde(v):
    if v["piles"] == 0 or spare_energy(v, "main_lourde") < 1:
        return NO, "rien_a_piocher_ou_plus_d_energie"
    if any(J.base_id(j) == "consigne" for j in v["joker_hand"]) or owned(v, "cendrier"):
        return YES, "defausse_payee"  # 6483
    if v["remaining"] < 4:
        return NO, "trop_tard"
    return OPEN_NO, "pioche"  # audit : -0.31 +- 0.27


def _embuscade(v):
    if v["eff_trump"] is None or v["misere"]:
        return NO, "sans_atout"
    if owned(v, "embuscade"):
        return NO, "deja_armee"  # audit : -1.17 +- 0.16
    if v["me"] == J.PLAYER:
        # 09/11, JOUEUR seulement (bots inchanges, port Godot) -- joker_moments 42622233773 : 700 lancers,
        # precision 0.07, surtout le cas « tard » (OUVERT_OUI) ; utile tot dans la donne (defense
        # d'emballage 738/2396) -> tendre le piege tot, jamais en fin de donne
        if v["remaining"] < 6:
            return NO, "joueur_trop_tard"
        if v["declares"] and trumps(v) >= 5:
            return NO, "je_tiens_l_atout"
        return YES, "joueur_piege_tot"
    if v["remaining"] < 4:
        return OPEN_YES, "tard"
    if v["declares"] and trumps(v) >= 5:
        return OPEN_NO, "je_tiens_l_atout"
    return OPEN_NO, "contre_les_coupes"  # audit : -1.20 +- 0.38 en moyenne, le reseau choisit le moment


def _kermesse(v):
    if v["misere"]:
        return NO, "misere"
    if v["remaining"] < 5:
        return NO, "tard"  # audit : -3.70
    if faces(v) >= 4:
        return OPEN_YES, "figures_en_main"
    # 03/11 search_joker_rules (run 41585901856) : OUI force +1.47 +- 0.70 pts/match (NON force : -54)
    return YES, "peu_de_figures"


def _inversion(v):
    if v["misere"]:
        return (NO, "declarant_misere") if v["misere_declarer"] else (OPEN_NO, "defense_misere")
    if v["declares"]:
        return NO, "je_declare"  # audit : -17.9
    if v["remaining"] < 6:
        return OPEN_NO, "tard"
    if v["level"] >= 8:
        return OPEN_YES, "gros_contrat_adverse"
    if honours(v) <= 1:
        return OPEN_YES, "main_basse"
    return NO, "defense_ordinaire"  # 03/11 search_joker_rules : NON force +2.24 +- 0.70 pts/match


def _coup_du_chapeau(v):
    if v["remaining"] < 4:
        return OPEN_NO, "tard"
    if v["misere"]:
        return YES, "misere"  # audit : +1.24 +- 0.13 ; 03/11 search_joker_rules : OUI force +0.05 +- 0.03
    return OPEN_NO, "main"  # audit : negatif quelle que soit la main, le reseau choisit


def _faux_pas(v):
    # dcf1 : aucune carte fournie ne prend le pli, un atout le prend
    return (YES, "renonce_qui_prend") if v["faux_pas_wants"] and not v["best_friendly"] else (NO, "pas_besoin")


# --- joueur : cartes de pli ------------------------------------------------------

def _hyp_win(v, jid):
    return v["position"] > 0 and v["wins_with"].get(jid, False)


def _cameleon(v):
    if not want_trick(v) or v["best_friendly"]:
        return NO, "pas_besoin"
    if v["position"] == 3 and _hyp_win(v, "cameleon"):
        return YES, "dame_gagne_en_dernier"
    # 09/11 (joker_moments 42622233773 : 579 utiles, 91 lancers) : aussi en 3e, quand le Valet gagne
    # et que je n'ai pas de carte legale qui gagne (le Valet joker economise mes cartes)
    if v["position"] == 2 and _hyp_win(v, "cameleon") and not v["can_win_now"]:
        return YES, "valet_gagne_en_troisieme"
    return NO, "ne_gagne_pas"


def _double_valet(v):
    # 09/11 (joker_moments 42622233773 : bien_vu 0.03, utile surtout en emballage, les deux camps) :
    # le pli gagne par le Valet vaut 2 -> aussi par-dessus un ami en dernier (le pli compte double
    # et la main garde sa carte)
    if not want_trick(v):
        return NO, "pas_besoin"
    if v["position"] == 3 and _hyp_win(v, "double_valet"):
        return YES, ("double_le_pli_de_l_ami" if v["best_friendly"] else "valet_gagne_en_dernier")
    return NO, "ne_gagne_pas"


def _borgne(v):
    if not want_trick(v) or v["best_friendly"] or v["position"] == 0:
        return NO, "pas_besoin"
    if not _hyp_win(v, "borgne"):
        return NO, "coupe"
    if v["position"] == 3 or not any(suit_of(x) == v["led"] and rank_of(x) == ACE for x in v["hand"]):
        return YES, "as_de_la_demandee"
    return NO, "j_ai_l_as"


def _atout_errant(v):
    if not want_trick(v) or v["best_friendly"]:
        return NO, "pas_besoin"
    return (YES, "petit_atout_gagne_en_dernier") if v["position"] == 3 and _hyp_win(v, "atout_errant") else (NO, "ne_gagne_pas")


def _lose_card(v):
    """Zero / Miroir / Carte Fantome : le declarant de misere oblige de prendre."""
    return v["misere_declarer"] and v["position"] > 0 and v["forced_win"]


def _zero(v):
    if _lose_card(v):
        return YES, "evite_le_pli_de_misere"
    # 09/11 (joker_moments 42622233773 : 3 lancers, 55 occasions utiles manquees, surtout en emballage) :
    # meme logique que Miroir -- ne pas gacher un honneur sur un pli perdu ou deja a l'ami
    return _keep_honour(v)


def _keep_honour(v):
    """09/11 Miroir / Zero : la carte de joker remplace une carte de la main -> garder un honneur
    qu'il faudrait gacher sur un pli perdu, ou sous l'ami qui gagne deja."""
    if not want_trick(v) or v["position"] == 0 or len(v["hand"]) <= 1:
        return NO, "pas_besoin"
    if v["can_win_now"] and not v["best_friendly"]:
        return NO, "je_peux_prendre"
    if min(rank_of(x) for x in v["legal"]) >= QUEEN:
        return YES, "garde_un_honneur"
    return NO, "petite_carte_a_jeter"


def _miroir(v):
    if _lose_card(v):
        return YES, "evite_le_pli_de_misere"
    # 09/11 (joker_moments 42622233773 : jamais lance hors misere, utile surtout en defense d'emballage)
    return _keep_honour(v)


def _miroir2(v):
    if not v["copies"]:
        return NO, "rien_a_copier"
    wins = [w for _i, _r, w in v["copies"]]
    if _lose_card(v):
        return (YES, "evite_le_pli_de_misere") if not all(wins) else (NO, "copie_gagnante")
    if want_trick(v) and v["position"] == 3 and any(wins) and not v["best_friendly"] and not v["can_win_now"]:
        return YES, "copie_gagne_en_dernier"
    return _keep_honour(v)


def _carte_fantome(v):
    if _lose_card(v):
        return YES, "annule_le_pli_de_misere"
    if want_trick(v) and v["position"] == 3 and not v["best_friendly"] and not v["can_win_now"]:
        return YES, "annule_un_pli_adverse"
    return NO, "pas_besoin"


def _traitre(v):
    if v["position"] != 3:
        return NO, "pas_en_dernier"
    w = v["inverted_winner"]
    if v["misere"]:
        if v["misere_declarer"]:
            return (YES, "un_autre_prend") if v["forced_win"] and w != v["me"] else (NO, "pas_besoin")
        return (YES, "le_declarant_prend") if w in v["side"] and v["best_seat"] not in v["side"] else (NO, "pas_besoin")
    if not v["best_friendly"] and w in v["friends"] and not v["can_win_now"]:
        return YES, "renverse_vers_un_ami"
    return NO, "pas_besoin"


# --- joueur : sorts -----------------------------------------------------------------

def _never_info(v):
    return NO, "information_seulement"


def _courant_d_air(v):
    if len(v["hand"]) <= v["remaining"]:
        return NO, "pas_de_carte_en_trop"  # CourantDAir.on_play -> error "hand"
    # 6c54 : defausse la plus FORTE carte -> un joker de misere
    return (YES, "jette_ma_plus_forte") if v["misere_declarer"] else (NO, "garde_ma_plus_forte")


def _tournee_generale(v):
    return (YES, "soupcon_haut") if v["suspicion"] >= 6 else (NO, "soupcon_bas")


def _gueule_de_bois(v):
    # 6c54 : les adversaires jouent leur plus FORTE carte legale -> attaque et defense d'une misere
    if not v["misere"]:
        # 09/11 (joker_moments 42622233773 : jamais lance hors misere, 107 occasions utiles manquees,
        # emballage et trou) : j'entame et je tiens un As hors atout -> leurs honneurs tombent dessous
        if v["position"] == 0 and any(rank_of(x) == ACE and suit_of(x) != v["eff_trump"] for x in v["hand"]):
            return YES, "entame_sous_l_as"
        return NO, "hors_misere"
    return (YES, "force_les_hautes") if v["position"] <= 1 else (NO, "trop_tard_dans_le_pli")


def _echange_de_manche(v):
    if v["misere"]:
        return NO, "misere"
    if v["remaining"] < 4:
        return NO, "tard"
    return YES, "prend_une_carte_adverse"


def _remonte_pli(v):
    # 4d7d, L'Hameçon : ma plus faible contre une carte au hasard, tot pour qu'elle serve encore
    if v["misere"]:
        return NO, "misere"
    return (YES, "vole_une_carte") if v["remaining"] >= 5 else (NO, "tard")


def _la_peche(v):
    # 4d7d : reprend le dernier joker si l'energie paie aussi sa relance
    top = v["discard_top"]
    if not top or J.base_id(top) == "la_peche" or J.jcost(top) < 1:
        return NO, "rien_a_reprendre"
    return (YES, "relance_payable") if v["energy"] >= 1 + J.jcost(top) else (NO, "energie")


def _pli_refile(v):
    """6c54 : mon dernier pli passe a l'adversaire choisi (joker de misere)."""
    if not v["misere"] or v["my_tricks"] <= 0:
        return NO, "hors_misere_ou_aucun_pli"
    return (YES, "rend_un_pli") if v["misere_declarer"] else (YES, "charge_le_declarant")


def _defausse_discrete(v):
    """65a7 : ma misere, la demandee me forcerait a prendre -> je me defausse ailleurs."""
    if not v["misere_declarer"]:
        return NO, "hors_ma_misere"
    if v["position"] == 0:  # 177e : fenetre, la demandee encore inconnue
        if v["leads"]:
            return NO, "entame"
        tops = [min((rank_of(x) for x in v["hand"] if suit_of(x) == s), default=-1) for s in range(4)]
        return (YES, "couleur_dangereuse") if any(r >= QUEEN for r in tops) else (NO, "je_peux_passer_dessous")
    off = [x for x in v["hand"] if suit_of(x) != v["led"]]
    return (YES, "sort_du_pli_force") if v["forced_win"] and off else (NO, "je_peux_passer_dessous")


def _la_tournee(v):
    """65a7 : defense d'une misere, le declarant vise doit fournir sa plus forte (8f41 : toute la donne)."""
    if not v["misere"] or v["misere_declarer"] or owned(v, "la_tournee"):
        return NO, "hors_defense_de_misere_ou_arme"
    return (YES, "force_sa_plus_forte") if v["tournee_target"] >= 0 else (NO, "pas_de_cible")


def _faux_depart(v):
    if v["position"] != 3 or v["best_friendly"] or v["can_win_now"] or v["remaining"] < 2:
        return NO, "pas_besoin"
    return YES, "garde_la_main_au_camp"


def _contested(v):
    return not contract_made(v) and not hopeless_declarer(v)


def _pli_refile2(v):
    last = v["last_winner"]
    if last < 0:
        return NO, "aucun_pli"
    if v["misere"]:
        return (YES, "rend_le_pli") if last == v["me"] else (NO, "garde_ses_plis")
    return (YES, "vole_le_pli") if last in v["opponents"] and _contested(v) else (NO, "pas_besoin")


def _faux_depart2(v):
    if v["remaining"] < 2:
        return NO, "tard"
    if v["misere"]:
        if v["misere_declarer"]:
            return (YES, "je_ne_veux_pas_entamer") if v["leads"] else (NO, "pas_besoin")
        d = v["misere_opponents"]
        return (YES, "le_declarant_entame") if d and v["leader"] not in d else (NO, "pas_besoin")
    return (YES, "je_reprends_la_main") if v["leader"] in v["opponents"] and aces(v) >= 1 else (NO, "pas_besoin")


def _la_tournee2(v):
    if owned(v, "la_tournee2") or v["remaining"] < 4:
        return NO, "tard_ou_arme"
    return YES, "force_ses_hautes"


def _cadeau_empoisonne2(v):
    return (NO, "arme") if owned(v, "cadeau_empoisonne2") else (YES, "deux_plis_de_moins")


def _coeur_de_zinneke2(v):
    if v["misere"] or v["remaining"] < 5 or owned(v, "coeur_de_zinneke2"):
        return NO, "misere_tard_ou_arme"
    good = _count(v, lambda x: suit_of(x) != v["trump"] and rank_of(x) >= KING)
    return (YES, "gains_hors_atout") if good >= 2 else (NO, "peu_de_gains_hors_atout")


def _coeur_de_zinneke3(v):
    if v["misere"] or v["remaining"] < 5 or owned(v, "coeur_de_zinneke3"):
        return NO, "misere_tard_ou_arme"
    small = _count(v, lambda x: suit_of(x) != v["trump"] and rank_of(x) <= J.CoeurDeZinneke3.HIGHEST)
    return (YES, "petites_hors_atout") if small >= 4 else (NO, "peu_de_petites")


def _carte_maitresse(v):
    if not v["leads"] or v["misere"] or owned(v, "manche_truquee"):  # Manche Truquee prend deja le pli
        return NO, "pas_a_l_entame"
    return (YES, "entame_une_maitresse") if v["masters"] else (NO, "pas_de_maitresse")


def _croupier_endormi4(v):
    # sert la donne suivante : l'energie qui reste en fin de donne
    return (YES, "coupe_la_prochaine") if v["remaining"] <= 5 else (NO, "garde_l_energie")


def _manche_truquee(v):
    # 177e : lancee avant le pli, ma carte le prend quoi qu'il arrive et il compte double
    if not want_trick(v) or contract_made(v) or hopeless_declarer(v):
        return NO, "pas_besoin"
    return YES, "pli_double_decisif"


def _valet_borgne(v):
    if v["misere"]:
        if v["misere_declarer"] and v["my_tricks"] > v["level"]:
            return YES, "misere_chutee"
        return NO, "misere_en_cours"
    if hopeless_declarer(v):
        return YES, "contrat_perdu"
    if not v["declares"] and contract_made(v):
        return YES, "contrat_adverse_fait"
    return NO, "donne_jouable"


def _horloge_arretee(v):
    if v["misere"]:
        # 09/11 (joker_moments 42622233773) : 0 occasion utile sur ~120 en misere, l'ancien cas
        # fige_la_misere ne rapportait rien
        return NO, "misere"
    # 09/11 : utile surtout au camp DECLARANT (trou 26/42, force +34 ; emballage 18/66) que l'ancienne
    # regle ne lancait jamais -> le declarant qui mene aux plis rafle les plis restants
    mine = v["tricks_won"][v["me"]] + sum(v["tricks_won"][s] for s in v["friends"])
    theirs = sum(v["tricks_won"][s] for s in v["opponents"])
    if v["declares"] and v["remaining"] >= 2 and mine > theirs and not contract_made(v):
        return YES, "declarant_mene_rafle_le_reste"
    # 6c54 : les plis restants vont au camp qui en a le plus -> la defense doit mener
    defence = sum(v["tricks_won"]) - v["declarer_tricks"]
    if (not v["declares"] and v["level"] - v["declarer_tricks"] >= 2 and v["remaining"] >= 2
            and defence > v["declarer_tricks"]):
        return YES, "contrat_adverse_pas_fait"
    return NO, "pas_besoin"


def _pourboire2(v):
    # des sous, pas des points : l'energie qui serait perdue en fin de donne
    return (YES, "energie_restante") if v["remaining"] <= 4 else (NO, "garde_l_energie")


def _regard_furtif2(v):
    if not v["leads"] or v["misere"] or owned(v, "regard_furtif2"):
        return NO, "pas_a_l_entame"
    held = _count(v, lambda x: suit_of(x) != v["trump"] and QUEEN <= rank_of(x) <= KING and x not in v["masters"])
    return (YES, "bloque_la_carte_qui_me_bat") if held else (NO, "rien_a_liberer")


def _impasse(v):
    if not v["leads"] or v["misere"] or owned(v, "impasse"):
        return NO, "pas_a_l_entame"
    return (YES, "le_roi_sous_mon_as") if v["forks"] else (NO, "pas_d_as")


def _renonce(v):
    if owned(v, "renonce") or v["remaining"] < 5:
        return NO, "tard_ou_arme"
    short = any(sum(1 for x in v["hand"] if suit_of(x) == s) <= 2 for s in range(4))
    return (YES, "couleur_courte") if short else (NO, "main_reguliere")


def _sacrifice(v):
    if v["leads"] or owned(v, "sacrifice"):
        return NO, "mon_entame"
    return (YES, "gratuit_avec_un_honneur") if _count(v, lambda x: rank_of(x) >= KING) else (NO, "ni_as_ni_roi")


def _pourboire(v):
    # pas de points : seulement l'energie qui serait perdue en fin de donne
    if v["remaining"] <= 2 and (v["can_win_now"] or v["position"] == 0) and v["energy"] >= 1:
        return YES, "energie_restante"
    return NO, "garde_l_energie"


# --- joueur : jokers de combos (6483) : heuristiques, non mesurees ---------------------

def _castable_others(v, jid):
    """Les autres jokers de ma main qui se lancent a un tour de pli."""
    return [j for j in v["joker_hand"] if J.base_id(j) != J.base_id(jid) and J.jtype(j) not in ("passif", "enchere")]


def _jacks(v):
    """Mes Valets, ceux des jokers de pli compris (Cameleon, Double Valet)."""
    return _count(v, lambda x: rank_of(x) == JACK) + sum(1 for j in v["joker_hand"] if J.base_id(j) in ("cameleon", "double_valet"))


def _valets_aura(jid):
    def judge(v):
        if v["misere"] or v["remaining"] < 5 or owned(v, jid):
            return NO, "misere_tard_ou_arme"
        return (YES, "valets_en_main") if _jacks(v) >= 2 else (NO, "peu_de_valets")
    return judge


def _valet_de_chambre(v):
    if owned(v, "valet_de_chambre"):
        return NO, "deja_arme"
    wanted = [j for j in _castable_others(v, "valet_de_chambre") if J.base_id(j) in J.VALET_FAMILY and J.jcost(j) > 0]
    return (YES, "valet_a_prix_zero") if wanted else (NO, "pas_de_valet_a_payer")


def _complice(v):
    if owned(v, "complice"):
        return NO, "deja_arme"
    return (YES, "remise_utile") if any(J.jcost(j) > 0 for j in _castable_others(v, "complice")) else (NO, "rien_a_payer")


def _feu_de_paille(v):
    if v["remaining"] <= 2:
        return YES, "fin_de_donne"
    return (NO, "energie_encore_utile") if any(J.jcost(j) <= v["energy"] for j in _castable_others(v, "feu_de_paille")) else (YES, "energie_sans_emploi")


def _ardoise(v):
    others = _castable_others(v, "ardoise")
    if any(J.base_id(j) == "feu_de_paille" for j in others):
        return YES, "alimente_le_feu"
    # Refrain relance L'Ardoise pour 1 ⚡ : 1 ⚡ net de plus, a condition d'avoir un joker a financer
    loan = J.Ardoise.LOAN + (J.Ardoise.LOAN - J.jcost("refrain") if any(J.base_id(j) == "refrain" for j in others) else 0)
    gap = any(J.base_id(j) != "refrain" and v["energy"] < J.jcost(j) <= v["energy"] + loan for j in others)
    return (YES, "paie_un_joker_hors_de_prix") if gap else (NO, "pas_besoin")


def _addition(v):
    if v["played"] >= 2:
        return YES, "deux_jokers_joues"
    return (YES, "fin_de_donne") if v["remaining"] <= 2 else (NO, "attend_d_autres_jokers")


def _pot_commun(v):
    heat = v["suspicion"]
    if heat >= 4:
        return YES, "chaleur_haute"
    return (YES, "fin_de_donne") if v["remaining"] <= 2 and heat >= 2 else (NO, "trop_peu_de_chaleur")


def _trouble_fete(v):
    return (YES, "plis_a_venir") if v["remaining"] >= 6 and aces(v) >= 1 else (NO, "trop_peu_de_plis")


def _cierge(v):
    """Chaque ⚡ restant coute 2 points : il faut de quoi les depenser."""
    spend = sum(J.jcost(j) for j in _castable_others(v, "cierge"))
    return (YES, "energie_utile") if v["remaining"] >= 8 and spend >= 3 else (NO, "energie_perdue")


def _verre_de_trop(v):
    if owned(v, "verre_de_trop") or v["remaining"] < 4:
        return NO, "tard_ou_arme"
    left = v["energy"] - J.jcost("verre_de_trop")
    payable = [j for j in _castable_others(v, "verre_de_trop") if J.jcost(j) <= left]
    return (YES, "enchainement_possible") if v["played"] + 1 + len(payable) >= J.VerreDeTrop.EVERY else (NO, "pas_trois_jokers")


def _refrain(v):
    spell = v["last_spell"]
    if not spell or J.jsuspicion(spell) > 0 or J.base_id(spell) == "complice2":  # pas de boucle Refrain <-> Complice2
        return NO, "pas_de_sort_ou_suspect"
    if J.base_id(spell) == "coup_de_vent":  # gratuit et en main d'avance : il attend la prochaine coupe adverse
        return (YES, "garde_un_coup_de_vent") if v["remaining"] >= 3 and not v["misere"] else (NO, "relance_inutile")
    return (YES, "relance_utile") if rule(v, spell)[0] in (YES, OPEN_YES) else (NO, "relance_inutile")


# --- joueur : jokers Dominion (a76f) : la main de jokers part a la defausse en fin de donne,
# une pioche ne vaut que si elle peut encore servir dans CETTE donne ---------------------

def _energy_after(v, jid):
    return v["energy"] - J.jcost(jid)


def _draws_pay(v, jid, need=1):
    """Assez de plis et d'energie apres lui pour lancer ce qu'il pioche."""
    return v["remaining"] >= 3 and _energy_after(v, jid) >= need


def _chope_vide3(v):
    return YES, "village"  # pioche 1 et +2 : net +1 et une carte


def _addition2(v):
    return YES, "marche"  # +1 / pioche 1 / +1 sou pour 1 : jamais perdant


def _complice2(v):
    if owned(v, "complice2"):
        return NO, "deja_arme"
    left = _energy_after(v, "complice2")
    for j in v["joker_hand"]:
        if J.jtype(j) != "sort" or J.base_id(j) in ("complice2", "refrain") or J.make_effect(j, v["me"]).scope == J.HAND:
            continue
        if J.jcost(j) <= left and rule(v, j)[0] in (YES, OPEN_YES):
            return YES, "double_un_sort_utile"
    return NO, "rien_a_doubler"


def _ardoise2(v):
    if v["debt"] > 0:
        return NO, "deja_endette"
    return (YES, "pioche_a_credit") if _draws_pay(v, "ardoise2") else (NO, "tard_ou_sans_energie")


def _tournee_generale2(v):
    # 09/11 (joker_moments 42622233773 : 84 lancers, precision 0.04) : chaque adversaire pioche 1 ->
    # rentable seulement face a UN adversaire (defense de solo 20/112, force +19), jamais en misere
    if v["misere"] or len(v["opponents"]) != 1:
        return NO, "trop_d_adversaires_servis"
    return (YES, "grosse_pioche") if _draws_pay(v, "tournee_generale2") else (NO, "tard_ou_sans_energie")


def _valet_de_chambre2(v):
    # pointless() a filtre : un Valet est dans la pioche
    return (YES, "va_chercher_le_valet") if v["remaining"] >= 2 else (NO, "trop_tard")


def _cendrier2(v):
    return (YES, "pioche_gratuite") if v["remaining"] >= 2 else (NO, "trop_tard")


def _feu_de_paille2(v):
    return (YES, "sort_gratuit_possible") if v["remaining"] >= 2 else (NO, "trop_tard")


def _la_peche2(v):
    # acb9 : reprendre au choix un joker utile de la defausse
    if v["remaining"] < 2:
        return NO, "trop_tard"
    return (YES, "reprend_l_utile") if v["discard_wanted"] else (NO, "rien_a_reprendre")


def _beau_valet2(v):
    # 55e9 : une pioche par Valet (vraie carte) en main, 3 max ; tot, tant que les Valets sont en main
    jacks = _count(v, lambda x: rank_of(x) == JACK)
    if v["remaining"] < 2:
        return NO, "trop_tard"
    return (YES, "valets_en_main") if jacks else (NO, "pas_de_valet")


def _meche_courte2(v):
    # 55e9 : tout contrat, +1 ⚡ par pli perdu par mon camp (3 max, le 3e pioche) : tot dans la donne
    if owned(v, "meche_courte2"):
        return NO, "deja_arme"
    return (YES, "plis_perdus_payes") if v["remaining"] >= 6 else (NO, "tard")


def _defausse_discrete2(v):
    # 55e9 : tout contrat, ce pli je ne fournis pas et ma carte ne gagne pas
    if v["position"] == 0:
        return NO, "entame_ou_demandee_inconnue"
    off = [x for x in v["hand"] if suit_of(x) != v["led"]]
    if not off or len(v["legal"]) == len(v["hand"]):
        return NO, "deja_libre"
    if v["misere_declarer"]:
        return (YES, "sort_du_pli_force") if v["forced_win"] else (NO, "je_peux_passer_dessous")
    if v["can_win_now"]:
        return NO, "je_peux_gagner"
    # le pli est perdu pour moi : garder un honneur de la demandee, jeter une petite ailleurs
    low = min(rank_of(x) for x in v["legal"])
    return (YES, "sauve_un_honneur") if low >= JACK and min(rank_of(x) for x in off) < low else (NO, "petite_a_fournir")


def _consigne2(v):
    if v["remaining"] < 3:
        return NO, "trop_tard"
    return (YES, "recycle_l_inutile") if v["spares"] else (NO, "rien_a_jeter")


def _vieille_habitude2(v):
    missing = J.VieilleHabitude2.HAND - (len(v["joker_hand"]) - 1)
    return (YES, "main_a_remplir") if missing >= 2 and _draws_pay(v, "vieille_habitude2") else (NO, "main_pleine_ou_tard")


def _mauvais_perdant2(v):
    return (YES, "vide_les_mains_adverses") if v["enemy_jokers"] >= 2 and v["remaining"] >= 3 else (NO, "peu_a_gagner")


def _poche_interieure3(v):
    return (YES, "choisit_sa_pioche") if v["remaining"] >= 2 else (NO, "trop_tard")


def _courant_d_air2(v):
    return (YES, "souffle_ou_pioche") if v["remaining"] >= 2 else (NO, "trop_tard")


def _meche_courte3(v):
    if owned(v, "meche_courte3"):
        return NO, "deja_arme"
    return (YES, "plis_perdus_piochent") if v["remaining"] >= 5 else (NO, "tard")


def _croupier_endormi3(v):
    if owned(v, "croupier_endormi3") or v["remaining"] < 4:
        return NO, "tard_ou_arme"
    return (YES, "je_vais_perdre_des_plis") if v["misere_declarer"] or honours(v) <= 3 else (NO, "main_forte")


def _trouble_fete2(v):
    # pointless() a filtre : contrat adverse ; les plis du partenaire de defense comptent
    if owned(v, "trouble_fete2"):
        return NO, "deja_arme"
    return (YES, "plis_a_venir") if v["remaining"] >= 5 else (NO, "trop_peu_de_plis")


def _cierge2(v):
    if owned(v, "cierge2"):
        return NO, "deja_arme"
    return (YES, "plis_a_venir") if v["remaining"] >= 7 else (NO, "tard")


def _poche_interieure2(v):
    return YES, "trie_la_pioche"  # 0 : ne sert que les pioches suivantes, jamais perdant


# --- joueur : pieges -----------------------------------------------------------------

def _fausse_piste(v):
    if owned(v, "fausse_piste") or v["enemy_jokers"] == 0:
        return NO, "inutile"
    return (YES, "contre_les_jokers") if v["remaining"] >= 6 else (NO, "tard")


def _collet(v):
    # 6c54 : ma prochaine carte ne peut pas gagner son pli -> la sortie d'une misere
    if not v["misere_declarer"] or owned(v, "collet"):
        return NO, "hors_ma_misere_ou_arme"
    return (YES, "evite_un_pli_force") if v["forced_win"] or v["leads"] else (NO, "je_peux_passer_dessous")


def _contre_espionnage(v):
    if owned(v, "contre_espionnage") or not v["eye"]:
        return NO, "inutile"
    return (YES, "soupcon_haut") if v["suspicion"] >= 6 else (NO, "soupcon_bas")


def _contre_espionnage2(v):
    if owned(v, "contre_espionnage2") or not v["eye"]:
        return NO, "inutile"
    return (YES, "soupcon_haut") if v["suspicion"] >= 6 else (NO, "soupcon_bas")


def _croupier_endormi(v):
    if owned(v, "croupier_endormi") or v["remaining"] < 5:
        return NO, "tard_ou_arme"
    if v["misere_declarer"] or honours(v) <= 1:
        return YES, "je_vais_perdre_des_plis"
    return NO, "main_forte"


def _cadeau_empoisonne(v):
    """65a7 : sa prochaine defausse prend le pli -> tot dans la misere adverse."""
    if not v["misere"] or v["misere_declarer"] or owned(v, "cadeau_empoisonne"):
        return NO, "hors_defense_de_misere_ou_arme"
    return (YES, "punit_sa_defausse") if v["remaining"] >= 4 else (NO, "tard")


def _croupier_endormi2(v):
    if owned(v, "croupier_endormi2") or v["remaining"] < 5:
        return NO, "tard_ou_arme"
    return (YES, "je_vais_perdre_des_plis") if v["misere_declarer"] or honours(v) <= 1 else (NO, "main_forte")


def _dette_de_jeu(v):
    if v["position"] == 0:  # 177e : fenetre, on vise le meneur adverse
        if v["misere"] or v["leader"] not in v["opponents"] or aces(v) > 0:
            return NO, "pas_sur"
        return YES, "le_meneur_paie"
    if v["position"] != 3 or v["best_friendly"] or v["can_win_now"]:
        return NO, "pas_sur"
    return YES, "le_gagnant_paie"


# --- joueur : auras ------------------------------------------------------------------

def _fumee_de_pipe(v):
    suspects = sum(1 for j in v["joker_hand"] if J.jsuspicion(j) > 0)
    return (YES, "cache_le_soupcon") if v["suspicion"] >= 5 and suspects >= 1 else (NO, "inutile")


def _fumee_de_pipe2(v):
    # 3fed : avant les jokers qui chauffent (Arriere-salle/Cave) de ma main, chacun pioche (2 max)
    if owned(v, "fumee_de_pipe2"):
        return NO, "deja_arme"
    heaters = sum(1 for j in v["joker_hand"] if J.jsuspicion(j) > 0)
    if v["remaining"] < 2:
        return NO, "trop_tard"
    return (YES, "pioche_sur_la_chaleur") if heaters >= 1 else (NO, "rien_qui_chauffe")


def _silence_du_cercle(v):
    return (YES, "bloque_les_adversaires") if v["enemy_jokers"] >= 2 and v["remaining"] >= 4 else (NO, "inutile")


def _lune_noire(v):
    # dcf1 : les atouts fusionnent avec leur jumelle -> a jouer quand la fusion me sert
    if v["misere"] or v["eff_trump"] is None or v["remaining"] < 5:
        return NO, "sans_atout_misere_ou_tard"
    if owned(v, "lune_noire"):
        return NO, "deja_armee"
    # 09/11 (joker_moments 42622233773 : precision 0.12, bien_vu 0.03) : jamais utile au camp declarant
    # (0/11 lancers) ; utile en DEFENSE (emballage 41/103, solo 38/103, force +24) : la jumelle de
    # l'atout devient atout -> mes cartes de la jumelle sont de nouveaux atouts
    if v["declares"]:
        return NO, "declarant_fusion_aide_la_defense"
    twin = J.BLACK_TWIN.get(v["eff_trump"], v["eff_trump"])
    new_trumps = _count(v, lambda x: suit_of(x) != v["eff_trump"]
                        and J.BLACK_TWIN.get(suit_of(x), suit_of(x)) == twin)
    return (YES, "defense_gagne_des_atouts") if new_trumps >= 2 else (NO, "peu_de_jumelles")


def _coeur_de_zinneke(v):
    if v["misere"] or v["remaining"] < 5:
        return NO, "misere_ou_tard"
    good = _count(v, lambda x: suit_of(x) == J.HEARTS and (rank_of(x) >= QUEEN or v["trump"] == J.HEARTS))
    return (YES, "coeurs_maitres") if good >= 2 else (NO, "peu_de_coeurs")


def _brouillard(v):
    # 6c54 : la couleur choisie est l'atout des plis que j'entame. 8ebd : ma meilleure couleur hors
    # atout (main_de_fer_suit, plis estimes expert_bot), seulement si elle vaut >= 1 pli de plus que
    # l'atout du contrat (avant : ma plus longue couleur, meme faible ou deja atout)
    if v["misere"]:
        return NO, "misere"
    if v["remaining"] < 6:
        return NO, "tard"
    from agents import expert_bot
    best = main_de_fer_suit(v["hand"], v["trump"])
    gain = expert_bot.estimate_tricks(v["hand"], best) - expert_bot.estimate_tricks(v["hand"], v["trump"])
    return (YES, "meilleur_atout_a_mon_entame") if gain >= 1 else (NO, "atout_deja_bon")


def _meche_courte(v):
    """65a7 : +1 energie par pli perdu dans ma misere (8f41 : 3 max, le 3e pioche un joker)."""
    if not v["misere_declarer"] or owned(v, "meche_courte"):
        return NO, "hors_ma_misere_ou_arme"
    return (YES, "plis_perdus_payes") if v["remaining"] >= 3 else (NO, "tard")


def _treizieme_carte(v):
    if v["misere"]:
        # 8f41 : dans ma misere, ma carte des derniers plis ne gagne jamais
        if v["misere_declarer"] and not owned(v, "treizieme_carte") and v["remaining"] >= 2:
            return YES, "ma_misere_derniers_plis"
        return NO, "misere"
    return (YES, "dernier_pli") if v["remaining"] >= 2 else (NO, "trop_tard")


def _main_de_fer(v):
    # pointless() a deja filtre : emballage ou solo adverse, aucune carte posee
    return YES, "atout_adverse_change"


RULES = {
    "main_de_fer": _main_de_fer,
    "coup_de_vent": _coup_de_vent, "main_lourde": _main_lourde, "embuscade": _embuscade, "kermesse": _kermesse,
    "inversion": _inversion, "coup_du_chapeau": _coup_du_chapeau, "faux_pas": _faux_pas,
    "cameleon": _cameleon, "double_valet": _double_valet, "borgne": _borgne, "atout_errant": _atout_errant,
    "zero": _zero, "miroir": _miroir, "carte_fantome": _carte_fantome, "traitre": _traitre,
    "coup_d_oeil": _never_info, "regard_furtif": _never_info, "livre_de_comptes": _never_info,
    "courant_d_air": _courant_d_air, "tournee_generale": _tournee_generale, "gueule_de_bois": _gueule_de_bois,
    "echange_de_manche": _echange_de_manche, "remonte_pli": _remonte_pli, "la_peche": _la_peche, "pli_refile": _pli_refile, "faux_depart": _faux_depart,
    "manche_truquee": _manche_truquee, "valet_borgne": _valet_borgne, "horloge_arretee": _horloge_arretee,
    "pourboire": _pourboire,
    "fausse_piste": _fausse_piste, "collet": _collet, "contre_espionnage": _contre_espionnage,
    "croupier_endormi": _croupier_endormi, "dette_de_jeu": _dette_de_jeu,
    "fumee_de_pipe": _fumee_de_pipe, "fumee_de_pipe2": _fumee_de_pipe2, "silence_du_cercle": _silence_du_cercle, "lune_noire": _lune_noire,
    "coeur_de_zinneke": _coeur_de_zinneke, "brouillard_de_la_senne": _brouillard,
    "treizieme_carte": _treizieme_carte,
    "defausse_discrete": _defausse_discrete, "la_tournee": _la_tournee,
    "cadeau_empoisonne": _cadeau_empoisonne, "meche_courte": _meche_courte,
    "pli_refile2": _pli_refile2, "faux_depart2": _faux_depart2, "la_tournee2": _la_tournee2,
    "cadeau_empoisonne2": _cadeau_empoisonne2, "coeur_de_zinneke2": _coeur_de_zinneke2,
    "croupier_endormi2": _croupier_endormi2,
    "courant_d_air2": _courant_d_air2, "feu_de_paille3": _feu_de_paille2, "poche_interieure3": _poche_interieure3,
    "meche_courte3": _meche_courte3, "croupier_endormi3": _croupier_endormi3, "trouble_fete2": _trouble_fete2,
    "cierge2": _cierge2, "atout_errant2": _atout_errant,
    "contre_espionnage2": _contre_espionnage2, "coeur_de_zinneke3": _coeur_de_zinneke3,
    "croupier_endormi4": _croupier_endormi4, "carte_maitresse": _carte_maitresse,
    "addition3": _addition2, "miroir2": _miroir2, "pourboire2": _pourboire2, "regard_furtif2": _regard_furtif2,
    "impasse": _impasse, "renonce": _renonce, "sacrifice": _sacrifice,
    "beau_valet": _valets_aura("beau_valet"), "bal_des_valets": _valets_aura("bal_des_valets"),
    "valet_de_chambre": _valet_de_chambre, "feu_de_paille": _feu_de_paille, "ardoise": _ardoise,
    "addition": _addition, "complice": _complice, "verre_de_trop": _verre_de_trop, "refrain": _refrain,
    "pot_commun": _pot_commun, "trouble_fete": _trouble_fete, "cierge": _cierge,
    "chope_vide3": _chope_vide3, "addition2": _addition2, "complice2": _complice2, "ardoise2": _ardoise2,
    "tournee_generale2": _tournee_generale2, "valet_de_chambre2": _valet_de_chambre2, "cendrier2": _cendrier2,
    "feu_de_paille2": _feu_de_paille2, "consigne2": _consigne2, "vieille_habitude2": _vieille_habitude2,
    "mauvais_perdant2": _mauvais_perdant2, "poche_interieure2": _poche_interieure2, "la_peche2": _la_peche2,
    "beau_valet2": _beau_valet2, "meche_courte2": _meche_courte2, "defausse_discrete2": _defausse_discrete2,
}


def main_de_fer_suit(cards, trump):
    """7567 : ma meilleure couleur autre que l'atout adverse."""
    from agents import expert_bot
    return max((s for s in range(4) if s != trump), key=lambda s: (expert_bot.estimate_tricks(cards, s), -s))


def target(v, jid):
    """Cible des jokers qui en demandent une (-1 sinon)."""
    b = J.base_id(jid)
    if b == "main_de_fer":
        return main_de_fer_suit(v["hand"], v["trump"])
    if b == "miroir2" and v["copies"]:
        wins = [i for i, _r, w in v["copies"] if w]
        lose = [i for i, _r, w in sorted(v["copies"], key=lambda x: x[1]) if not w]
        return (lose or wins)[0] if v["misere_declarer"] or v["best_friendly"] else (wins or lose)[0]
    if b == "dette_de_jeu":
        return v["best_seat"] if v["best_seat"] is not None else v["leader"]
    if b == "pli_refile2":
        if v["last_winner"] != v["me"]:
            return v["last_winner"]
        decl = [s for s in v["opponents"] if s in v["side"]]
        defs = [s for s in v["opponents"] if s not in v["side"]]
        return ((defs or decl) if v["misere_declarer"] else (decl or v["opponents"]))[0]
    if b == "faux_depart2":
        if v["misere_declarer"]:
            return v["opponents"][0]
        return v["misere_opponents"][0] if v["misere"] else v["me"]
    if b == "brouillard_de_la_senne":
        return main_de_fer_suit(v["hand"], v["trump"])  # 8ebd : meilleure couleur hors atout (avant : la plus longue)
    if b == "pli_refile":
        decl = [s for s in v["opponents"] if s in v["side"]]
        defs = [s for s in v["opponents"] if s not in v["side"]]
        return ((defs or decl) if v["misere_declarer"] else (decl or v["opponents"]))[0]
    if b == "faux_depart":
        return v["me"] if aces(v) >= 1 or not v["friends"] else v["friends"][0]
    if b == "la_tournee":
        return v["tournee_target"]
    if b == "cadeau_empoisonne":
        return v["misere_opponents"][0] if v["misere_opponents"] else -1
    if b in ("echange_de_manche", "coup_d_oeil", "regard_furtif", "regard_furtif2", "impasse"):
        decl = [s for s in v["opponents"] if s in v["side"]]
        return (decl or v["opponents"] or [s for s in range(NUM_PLAYERS) if s != v["me"]])[0]
    return -1


def tricks_hoped(cards):
    """Le Compte Juste : les plis que je compte faire, a l'enchere."""
    from agents import expert_bot
    est = max(expert_bot.estimate_tricks(cards, s) for s in range(4))
    return max(1, min(13, round(est)))


def wants_double(cards):
    """Brimborion Dore2 : declare avant d'annoncer, seulement sur une main de gros contrat."""
    return tricks_hoped(cards) >= 7


def value_target(jid, rules):
    """Cible d'un joker qui ne vise pas un siege (JokerEffects.targets_of), -1 sans."""
    effect = J.make_effect(jid, J.PLAYER)
    values = J.targets_of(effect, J.PLAYER, rules)
    cards = rules.hands()[J.PLAYER]
    b = J.base_id(jid)
    if not values:
        return -1
    if b == "addition3":
        return 0 if rules.state.can_draw(J.PLAYER) else 1
    if effect.target_kind() == "color":
        return max(values, key=lambda s: (sum(1 for c in cards if suit_of(c) == s), -s))
    if b == "compte_juste":
        return tricks_hoped(cards)
    if b == "pourboire2":
        return 0 if J.in_misere(J.PLAYER, rules) else min(values[-1], sum(1 for c in cards if rank_of(c) == ACE))
    return values[0]


def settle_card_choice(state, rules):
    """La carte nommee par Regard Furtif2 / L'Impasse, mieux que bot_picks (la plus haute)."""
    choice = state.choices[J.PLAYER]
    kind, options = choice.get("kind", ""), choice.get("options", [])
    mine = rules.hands()[J.PLAYER]
    trump = rules.game.trump_suit if rules.game is not None else None
    if kind == "impasse":
        good = [i for i, c in enumerate(options) if rank_of(c) == KING and suit_of(c) != trump and c + 1 in mine]
    elif kind == "block":  # la seule carte de sa main au-dessus de ma plus forte, dans une couleur hors atout
        good = []
        for s in range(4):
            top = max((c for c in mine if suit_of(c) == s), default=None)
            over = [] if top is None or s == trump else [i for i, c in enumerate(options) if suit_of(c) == s and c > top]
            if len(over) == 1 and any(suit_of(c) == s and c < top for c in options):
                good.append(over[0])
    else:
        return
    if good:
        state.choose(J.PLAYER, [max(good, key=lambda i: (rank_of(options[i]), -i))])


def lead_after_joker(hand, card):
    """Le joueur entame la couleur pour laquelle il vient de lancer Regard Furtif2 ou L'Impasse."""
    mine = hand.game.hands[J.PLAYER]
    for e in hand.rules.effects:
        named = e.blocked[0] if isinstance(e, J.RegardFurtif2) and e.blocked else getattr(e, "card", None) if isinstance(e, J.Impasse) else None
        if e.owner != J.PLAYER or e.spent or named is None or suit_of(named) == hand.game.trump_suit:
            continue
        suit = [c for c in mine if suit_of(c) == suit_of(named)]
        if suit and (isinstance(e, J.RegardFurtif2) or max(suit) > named):
            return max(suit)
    return card


# --- bots ---------------------------------------------------------------------------

def bot_action(hand, seat, logits=None, trace=None):
    """-> action 0..ACTION_DIM-1 (0 = aucun cast). `logits` (reseau) ou None
    (regles seules). `trace` (dict) recoit verdicts et source."""
    mask = hand.legal_casts(seat)
    if not any(mask[1:]):
        return _done(trace, 0, "regle:rien_de_lancable", {})
    v = view(hand, seat)
    verdicts = {}
    for a in range(1, J.ACTION_DIM):
        if mask[a]:
            verdicts[J.CASTABLE[a - 1]] = rule(v, J.CASTABLE[a - 1])
    order = [j for j in BOT_PRIORITY if j in verdicts]
    firm = [j for j in order if verdicts[j][0] == YES]
    if firm:
        return _done(trace, J.CASTABLE.index(firm[0]) + 1, "regle:" + verdicts[firm[0]][1], verdicts)
    opened = [j for j in order if verdicts[j][0] in OPEN]
    if not opened:
        return _done(trace, 0, "regle:aucun_oui", verdicts)
    if logits is not None:
        cands = [0] + [J.CASTABLE.index(j) + 1 for j in opened]
        best = max(cands, key=lambda i: logits[i])  # premier en cas d'egalite (ordre : aucun, puis priorite)
        return _done(trace, best, "reseau", verdicts)
    yes = [j for j in opened if verdicts[j][0] == OPEN_YES]
    if yes:
        return _done(trace, J.CASTABLE.index(yes[0]) + 1, "regle:" + verdicts[yes[0]][1], verdicts)
    return _done(trace, 0, "regle:ouvert_non_sans_reseau", verdicts)


def _done(trace, action, source, verdicts):
    if trace is not None:
        trace.update({"action": action, "source": source,
                      "verdicts": {j: {"verdict": vv, "regle": r} for j, (vv, r) in verdicts.items()}})
    return action


# --- joueur (siege 0) --------------------------------------------------------------------

def eye_risk(state, jid):
    """Lancer `jid` remplirait la jauge et ferait tomber la sanction de l'Oeil."""
    if J.jsuspicion(jid) == 0:
        return False
    rules = state.rules
    if rules is not None and (rules.hides_suspicion(J.PLAYER) or rules.sanction_shield(J.PLAYER) is not None):
        return False
    return state.suspicion + J.jsuspicion(jid) >= state.eye_threshold


def player_trick_choice(hand, candidates):
    """Premier joker (PLAYER_PRIORITY) que les regles lancent a ce tour de
    pli parmi `candidates` (Player._candidates) -> (jid, cible, id_regle) ou
    None. OUVERT_* = valeur par defaut (pas de reseau cote joueur)."""
    v = view(hand, J.PLAYER)
    rank = {j: i for i, j in enumerate(PLAYER_PRIORITY)}
    for jid in sorted(dict.fromkeys(candidates), key=lambda j: (rank.get(J.base_id(j), 999), j)):
        if eye_risk(hand.state, jid):
            continue
        verdict, rid = player_rule(v, jid)
        if PLAYER_TRACE is not None:
            PLAYER_TRACE.setdefault(rid, [0, 0])[0] += 1
        if verdict in (YES, OPEN_YES):
            if PLAYER_TRACE is not None:
                PLAYER_TRACE[rid][1] += 1
            return jid, target(v, jid), rid
    return None


def player_wants(hand, jid):
    """Verdict de la regle pour un joker du joueur (test de rentabilite : « bien joue »)."""
    if eye_risk(hand.state, jid):
        return False, "oeil:jauge_pleine"
    verdict, rid = player_rule(view(hand, J.PLAYER), jid)
    return verdict in (YES, OPEN_YES), rid


# --- joueur : enchere -------------------------------------------------------------------

def bid_view(cards, state, me=J.PLAYER):
    from agents import expert_bot
    best = max(range(4), key=lambda s: (expert_bot.estimate_tricks(cards, s), -s))
    return {"hand": sorted(cards), "energy": state.energy[me], "suspicion": state.suspicion,
            "est_tricks": expert_bot.estimate_tricks(cards, best),
            "aces": sum(1 for x in cards if rank_of(x) == ACE),
            "joker_hand": list(state.joker_hand[me])}


def bid_rule(bv, jid):
    b = J.base_id(jid)
    strong = bv["est_tricks"] >= 6  # assez pour un solo / un emballage meneur
    if b == "pot_de_vin":  # 6c54 : 1er pli de sa misere a 0
        from agents import expert_bot
        # hors piccolo : le pli annule ferait rater le « exactement 1 pli »
        kinds = [k for k in expert_bot.misere_kinds_for(bv["hand"]) if k != "piccolo"]
        return (YES, "pot_de_vin:misere_probable") if kinds else (NO, "pot_de_vin:pas_de_misere")
    if b == "rachat":
        return YES, "rachat:pli_de_plus"
    if b == "bluff":
        return (YES, "bluff:je_vais_declarer") if strong else (NO, "bluff:je_ne_declarerai_pas")
    if b == "compte_juste":
        return YES, "compte_juste:plis_estimes"
    if b in ("cartes_sur_table", "cartes_sur_table2", "cartes_sur_table3"):
        need = sum(J.jcost(j) for j in bv["joker_hand"] if J.jtype(j) != "enchere")
        return (YES, "cartes_sur_table:energie_utile") if need > bv["energy"] else (NO, "cartes_sur_table:energie_suffit")
    return NO, b + ":information_seulement"


def bid_target(jid, me=J.PLAYER):
    return (me + 1) % NUM_PLAYERS if J.base_id(jid) == "coup_d_oeil" else -1


def player_bid_choice(cards, state, candidates):
    bv = bid_view(cards, state)
    rank = {j: i for i, j in enumerate(BID_PRIORITY)}
    for jid in sorted(dict.fromkeys(candidates), key=lambda j: (rank.get(J.base_id(j), 999), j)):
        if eye_risk(state, jid):
            continue
        verdict, rid = bid_rule(bv, jid)
        if verdict in (YES, OPEN_YES):
            return jid, bid_target(jid), rid
    return None
