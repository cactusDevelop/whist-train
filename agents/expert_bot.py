"""ExpertBot : joueur a REGLES ECRITES, dicte par l'utilisateur (2026-09-27)
pour montrer a l'IA "ce que donne un bon joueur". Ce n'est PAS un reseau :
aucune donnee apprise, uniquement des regles de whist belge courantes.

Regles de l'utilisateur (message du 27/09, a garder a jour ici ET dans
IA_HISTOIRE_ET_FONCTIONNEMENT.md) :

ENCHERE -- trois contrats de predilection : proposition, emballage, solo.
  Jamais de misere (trop technique pour un bot simple). Le trou se joue
  quand il se declenche (automatique).
  - Plis "surs" d'une main pour un atout donne (estimate_tricks) : figures
    d'atout + longueur d'atout, as, series quasi garanties (A-R-D = 3 plis
    meme si un adversaire sec peut couper).
  - Proposer si >= 5 plis surs ; emballer si >= 3 (5 + 3 = emballage 8).
    (Seuils actuels : tune 40411623914 ; ces regles et celles du 27/10
    vivent en profils concurrents, PROFILES.)
  - L'emballeur surencherit d'un pli par pli supplementaire qu'il se voit
    faire (on suppose 5 plis chez le proposeur). Passe parole seulement
    s'il lui manque exactement 1 pli : le proposeur decide alors, une seule
    fois, et peut monter d'AUTANT de plis qu'il veut (regle confirmee par
    l'utilisateur le 27/09, whist-4-it 9c0dfb3, engine raise_contract_to) :
    le bot saute directement au niveau que l'equipe porte.
    Depuis le 29/12 (PAROLE_OPEN, parole_rule) : il passe la parole au lieu de se coucher
    des qu'un emballage peut encore passer devant ; le proposeur compte ses plis + ceux
    montres (niveau - 5) et n'annonce que le plus petit niveau qui passe devant.
  - Solo si >= 6 plis seul, en seconde priorite apres proposition/emballage.
  - Abondance (solo 9+) d'entree si >= 9 plis surs (ajout valide
    par l'utilisateur le 27/09).

JEU DE LA CARTE (roles solo/emballage/trou, les deux camps ; defense des
misères en version minimale) :
  - Compter : cartes jouees, renoms (un joueur qui ne fournit pas est en
    renom dans la couleur), annonces d'enchere (qui a propose/emballe
    quoi -> longueurs supposees).
  - Se mettre en renom (defausser la plus courte couleur) pour pouvoir
    couper ; jouer le renom du coequipier pour qu'il coupe ; ne pas encaisser
    dans une couleur ou un adversaire est en renom et a encore de l'atout.
  - Ne jamais surcouper ni depasser le coequipier maitre du pli.
  - Declarant d'emballage : tirer les atouts adverses, s'arreter si un des
    deux adversaires n'en a plus (2 atouts pour 1 : pas rentable) ou si le
    compte dit qu'ils n'en ont plus.
  - Position (l'un prend et entame, l'autre finit le pli) : NON encore code,
    sauf "laisser le pli au partenaire qui le tient".
  - Le systeme d'appel (signalisation facon bridge) : NON code (demande de
    l'utilisateur : "tu peux passer ca").

ECOLE DU WHIST (2026-09-27 soir, demande utilisateur : "ameliore l'ExpertBot
avec tous les comportements decrits dans l'Ecole du whist" --
whist-belgique.be/ecole, Thomas Lescot, fiches + exercices corriges). Seuls
les CONSEILS de jeu sont repris ; les regles restent celles de notre moteur
(engine/bidding.py, verifie contre Godot) -- le bot ne choisit jamais qu'une
action legale. Le mot "misere" n'a plus le sens "jamais" : voir plus bas.
  Enchere :
  - Proposition : en plus des 5 plis, une couleur d'au moins 4 cartes
    (« une proposition creuse coute cher au partenaire » ; l'exigence de
    deux honneurs, mesuree contre-productive, n'est pas gardee).
  - Solo : pas de longue sans honneurs (au moins 5 atouts dont 2 parmi
    A-R-D) ; abondance : au moins 3 honneurs a l'atout (« choisir comme
    atout une longue sans honneur » est le piege classique).
  - Emballeur surencheri : peut lacher l'emballage pour un solo dans une
    autre couleur si la main le porte vraiment (sinon relance ou passe).
  - Misere (misere_kinds_for) : « chaque couleur ecoulable de bas en haut »,
    mesure par misere_slack (ecart a l'echelle 2-4-6-8), seuils CALIBRES
    sur 150 000 donnes (MISERE_SLACK_MAX). Petite : apres le meilleur
    ecart. Piccolo : un As (« une seule levee maitrisable ») et le reste
    ecoulable. On vise la mieux payee que la main porte. « On n'ouvre pas la
    parole avec une misere » : le premier a parler attend (wait) s'il le
    peut. Misere surencherie : on monte a la misere suivante si la main la
    porte.
  Jeu de la carte :
  - Misere declarant : ecart = la carte la plus dangereuse, singleton haut
    d'abord ; passer juste sous le pli ; defausser d'abord les hautes cartes
    des couleurs courtes ; compter les cartes tombees. Piccolo : prendre son
    pli le plus tot possible, puis jouer comme en misere.
  - Misere defense : attaquer la couleur ou le declarant est le plus
    faible (main visible en etalee) ; piccolo : l'empecher de faire son
    unique pli, puis lui en faire prendre un deuxieme.
  - Defense avec atout : jamais d'entame d'atout de l'annonceur (« purger,
    c'est lui rendre service »), jouer la longue de la defense pour le
    forcer a couper ; jamais de faux renom (petit singleton devant le
    partenaire), seul un honneur sec est tolere.
  - Camp declarant : le proposeur purge, le partenaire rend l'atout ; en
    emballage, garder un atout de controle.

Le bot ne lit QUE l'information publique + sa propre main (PublicView),
jamais game.hands des autres : il ne peut pas tricher (sauf les mains
etalees, publiques par regle).
"""

import functools

from engine.bidding import (
    ACTION_PASS, ACTION_PASS_PAROLE, ACTION_RAISE, ACTION_WAIT, EMBALLAGE_MAX_LEVEL, EMBALLAGE_MIN_LEVEL,
    NUM_BID_ACTIONS, TROU_ASKED, bid_action_to_dict,
    legal_action_ids_with_hand,
    negatives_above,
)
from engine.cards import NUM_PLAYERS, NUM_SUITS, rank_of, suit_of, trick_winner
from engine.scoring import MISERE_ORDER

ACE, KING, QUEEN, JACK = 12, 11, 10, 9

# Seuils regles par scripts/expert_tune.py (cloud 40411623914, recherche coordonnee duplicate ;
# validation 60000 donnes neuves : +1.837 +-0.053 pt/donne vs anciens reglages, z 35).
# Anciennes valeurs (regles utilisateur du 27/09) : profil "joueur_0927" de PROFILES.
PROPOSE_MIN = 3  # plis surs pour proposer
# Bloc emballer + attente : profil expert_emb1027, vainqueur de la ligue 40651271548 (+0.124 +-0.052,
# z 2.4), promu le 30/10 (signalement « emballe avec 1 atout » : 1 pli sur suffisait, sans condition d'atouts).
# 12/11 (13e conseil) : 4 -> 3. A/B 28 vs expert +0.77 z31 (2 graines), +0.21..+0.34 vs joueur_1027/expert_tune1027 ;
# A/B 30 vs champ non-Expert bruite10 +0.72 z29, bruite25 +0.66 z27, acte1 +2.35 z70. Cellules defense < -3 SE
# = effet de selection (cellules par contrat JOUE par la variante), le total duplicate fait foi.
EMBALLER_MIN = 3  # plis surs pour emballer (au niveau 8)
SOLO_MIN = 6  # plis surs pour un solo seul
ABONDANCE_MIN = 10  # solo 10+ d'entree
PROPOSER_ASSUMED = 7  # ce que l'emballeur suppose chez le proposeur
EMBALLER_ASSUMED = 2  # longueur d'atout supposee chez l'emballeur
# Reglages des profils concurrents (PROFILES) ; neutre pour l'ExpertBot.
PROPOSE_TRUMP_HONOUR_TRICKS = 0  # plis d'honneurs d'atout exiges pour proposer (trump_honour_tricks)
EMBALLER_LONG_TRUMPS = 5  # emballer avec au moins ce nombre d'atouts...
EMBALLER_SHORT_TRUMPS = 4  # ... ou celui-ci avec au moins une figure (0, 0 = sans condition)
WAIT_BALANCED = True  # premier a parler, main moyenne repartie : attendre (pour emballer ensuite)
PROPOSER_TRUMPS_ASSUMED = 5  # longueur d'atout supposee chez le proposeur
# 14/11 piste ai_insights (400k, 43587316674 : proposer avec 5+ atouts rapporte +0.6..+11, l'ExpertBot ne
# propose que 29-84 % du temps) : proposer aussi une couleur d'au moins PROPOSE_LONG_TRUMPS cartes avec
# >= PROPOSE_LONG_MIN plis estimes (0 = desactive). Mesure A/B a33.
PROPOSE_LONG_TRUMPS = 0
PROPOSE_LONG_MIN = 0
# Ecole du whist (voir docstring) :
# « au moins quatre cartes avec deux honneurs » : les deux honneurs ont ete
# MESURES contre-productifs ici (duel duplicate 3000 donnes contre l'ancien
# bot : +1.11 sans eux, +0.73 avec -- trop de passes generales) ; seule la
# longueur est gardee.
PROPOSE_MIN_LENGTH, PROPOSE_MIN_HONOURS = 4, 0
SOLO_MIN_LENGTH, SOLO_MIN_TOP_HONOURS = 5, 1  # pas de « longue sans honneurs »
ABONDANCE_MIN_HONOURS = 3  # « sept a huit atouts avec trois honneurs »
# Prudence des encheres (signalement 2026-10-26 « contrats impossibles, surencheres
# abusives » ; audit scripts/expert_bid_audit.py : solo 67.6 %, emballage 12/13
# releve 44 % / 18 %). Mesure duplicate scripts/expert_bid_ab.py (cloud 40398240427,
# 6000 donnes, paires variante vs defaut, vrais points) : SOLO_MARGIN 1 -0.10 +-0.07,
# RAISE_MARGIN 1 -0.22 +-0.05 (plus prudent = PERD des points), RAISE_CAP 10 -0.01 +-0.02,
# RAISE_CAP 11 +0.012 +-0.007 -> seul le plafond 11 est garde (plus d'emballage 12/13).
SOLO_MARGIN = 0  # un solo de niveau L demande L + SOLO_MARGIN plis estimes
RAISE_MARGIN = 0  # une relance (solo, emballage, saut du proposeur) demande ce nombre de plis en plus
RAISE_CAP = 9  # (tune 40411623914 ; 11 avant) niveau maximal atteint par relance, saut ou emballage d'entree
# 12/11 A/B 27 (bid_audit 43070138406 : releves fatals emballage-9 10 %, solo-7 13 %, solo-8 15 %) :
# marge supplementaire CIBLEE par (famille, niveau vise) ; {} = aucun changement.
# 12/11 (12e conseil) : adversaires « humains bruites » pour mesurer la solidite hors champ ExpertBot (mesure seule,
# 0 = ExpertBot exact). Bruit DETERMINISTE par situation (meme main + memes coups legaux -> meme erreur) : le duplicate tient.
BID_SLIP = 0.0  # proba de se tromper d enchere : passe au lieu d annoncer, ou annonce bas niveau au lieu de passer
PLAY_SLIP = 0.0  # proba de jouer une carte legale au hasard
RAISE_ON_TOP = True  # relance / misere rejointe : toujours au-dessus du contrat en tete (docs/mesures/relances-20261226.md) ;
# whist-4-it 7f369ae1. False = ancienne regle (fixtures et parties d avant le 26/12)
# Reponse au passe parole elargi (scripts/parole_ab.py, docs/mesures/passe-parole-20261229.md) : neutre par defaut, mesure seule.
PAROLE_ASSUMED = None  # plis que le proposeur suppose alors chez l'emballeur (None = deduits du niveau a depasser)
PAROLE_CAP = None  # niveau maximal du proposeur a qui on passe la parole (None = RAISE_CAP)
PAROLE_OPEN = True  # parole_rule (docs/mesures/minimum-passe-parole-20261229.md) ; False = regle d avant le 29/12
RAISE_MARGIN_AT = {}  # {("emballage", 9): 1, ("solo", 7): 1, ...} : relance vers ce niveau
SOLO_MARGIN_AT = {}  # {8: 1} : solo d'entree a ce niveau
# 12/11 (14e conseil) : regle STRUCTURELLE de releve. A la relance, les plis de cote estimes dans une couleur
# ANNONCEE par l'adversaire (proposition / contrat) sont plafonnes a OPP_SUIT_CAP (sa longueur = coupes probables
# au 2e tour). None = regle coupee (defaut, comportement inchange) ; 1 = seul l'as compte ; 0 = rien ne compte.
OPP_SUIT_CAP = None


def _raise_margin(family, target):
    return RAISE_MARGIN + RAISE_MARGIN_AT.get((family, target), 0)
# Jeu de la carte (plaintes 2026-10-26 « overkill, defausse au lieu de couper ») :
NO_OVERTAKE = False  # coequipier gagnant, on fournit : toujours la plus petite (jamais le depasser)
RUFF_IF_OPP_LATER = False  # renonce, coequipier gagnant hors atout, un adversaire apres peut couper : couper
SECOND_HAND_LOW = False  # 2e a jouer, coequipier apres : petite carte meme avec une maitresse
SECOND_HAND_LOW_DEF = False  # idem, seulement en defense (A/B 09/11, piste PIMC) ; "team" = contrats d equipe seulement (A/B 25)
DISCARD_LONG = True  # defausse sans coupe : dans la couleur la plus LONGUE (garder ses gardes). PROMU 09/11 : A/B duplicate
# 6 runs +0.128..+0.235 (z 6.7-14.9, 100k donnes : +0.235 +-0.016), gain en defense ; contre les profils concurrents
# +0.12..+0.21 (run 42575821221). Ancienne regle (couleur la plus courte) = profil "expert_defausse_courte".
DISCARD_SIDE = None  # None = tous ; "def" / "decl" : DISCARD_LONG pour ce camp seulement (A/B 09/11)
DISCARD_KEEP_MATE = False  # avec DISCARD_WEAK : ne pas defausser la couleur d un coequipier (A/B 09/11)
DISCARD_WEAK = False  # defausse : couleur la plus pauvre en honneurs (V+), puis la plus longue (A/B 09/11)
SOLO_DRAW_ALL = False  # solo : tirer l atout tant qu UN adversaire peut en avoir (au lieu de 2) (A/B 09/11)
CASH_BEFORE_DRAW = False  # declarant qui tire sans atout maitre : encaisser d abord ses maitresses annexes sures (PIMC 09/11)
LAST_LEAD_MASTER = True  # entame par defaut sans couleur annexe (que de l atout, sans tirer) : la plus haute maitresse plutot
# que la plus petite. PROMU 09/11 (piste PIMC) : A/B +0.088 z 16.1 (80k), +0.044..+0.102 contre 3 profils (42581856371).
DUCK_RUFF_SECOND = False  # 2e a jouer en renonce, coequipier apres : defausser au lieu de couper (PIMC 09/11)
RUFF_RISK_VOID_ONLY = "all"  # None ; "def" / "all" : risque de coupe a l entame = renonce CONNUE seulement (sans le compte
# d enchere/longueurs). PROMU 09/11 ("all") : A/B +0.067 z 8.9 (80k ; "def" +0.028), +0.040..+0.046 contre 3 profils (42584813079).
PARTNER_SUIT_TOP_SHORT = False  # defense, couleur du coequipier, doubleton : entamer la plus haute (09/11)
DECL_LEAD_STRONG = False  # declarant, entame par defaut : couleur annexe la plus riche en honneurs, puis la plus longue (09/11)
DISCARD_LONG_TOP = False  # defausse longue, egalite de longueur : couleur a la tete la plus basse (09/11)
PARTNER_SUIT_HIGH = True  # defense, couleur du coequipier : la plus haute (hors tete de sequence). PROMU 09/11 :
# A/B +0.075 z 5.5 contre ExpertBot (60k) ; contre joueur_1027 / expert_tune1027 +0.001 / +0.014 (<= 1 % des donnes changent).
DISCARD_SHORT_WHEN_MATE = False  # coequipier gagnant le pli : defausse COURTE (se mettre en renom), sinon longue (09/11)
RUFF_HIGH_IF_UNSAFE = False  # aucune coupe sure : couper avec le plus HAUT atout gagnant (eviter la surcoupe) (09/11)
NO_OVERTAKE_POS = ()  # positions ou l on ne depasse jamais le coequipier gagnant en fournissant. PROMU 09/11 (2e, piste
# PIMC) : A/B +0.062 z 7.5 (80k), +0.016..+0.068 contre 3 profils (42593678581) ; en 3e -0.30 (rejete).
# 10/11 RETIRE (() ) : promu sous placements biaises (0,2)/(1,3) (declarants voisins = gain nul). Placements par camp :
# () +1.31 z 32 (A/B 21 42839891548) et +1.34 z 32 (A/B 22 42842339940) vs ExpertBot, + contre les 3 profils.
# 10/11 (conseil, desaccords PIMC emballage declarant, 2 runs 42773665572/42773670239) -- A/B, defauts inchanges :
NO_OVERTAKE_POS_SIDE = None  # "def" : NO_OVERTAKE_POS ne s applique qu en defense (le declarant 2e peut prendre avec une maitresse sure)
DECL_2ND_TAKE_SAFE = True  # PROMU 10/11 (A/B 22 : +0.125 z 9.7 sur NO_OVERTAKE_POS=(), + contre 4 profils) ; declarant 2e, coequipier gagnant, toutes mes cartes fournies le battent : prendre avec la plus petite SURE, sinon la plus haute
DRAW_NEED_MASTER = False  # contrat d equipe : ne tirer l atout qu avec un atout maitre en main
# 10/11 (conseil apres A/B 18 : PIMC PREND en 2e = partenaire SUR -> deblocage) -- A/B, defaut inchange :
FOLLOW_TRACE = None  # diagnostic 10/11 : dict -> compte les branches "coequipier gagnant, on fournit" (mesure seule)
UNBLOCK_2ND = None  # "decl" / "all" : 2e, coequipier gagnant SUR, <= 2 cartes fournies dont une maitresse : jouer la maitresse
DEF_LEAD_SEQ_ANY = False  # defense, entame par defaut : tete de sequence d honneurs de N IMPORTE quelle couleur annexe d abord (09/11)
DEF_LEAD_PASSIVE = False  # defense, entame par defaut : couleur la plus longue SANS honneur (V+) si possible (09/11)
NO_RUFF_PARTNER_2ND = False  # 2e en renonce, coequipier gagnant non sur : ne pas couper son pli (09/11)
DEF_NT_KEEP_MASTERS = None  # defense SANS atout en main (contrat a atout) : ne pas encaisser ses maitresses a l entame ; None / "all" / "late" (8 cartes ou moins) / "late_team" (idem, contrats d equipe) -- piste PIMC 10/11 (entame atouts0 pli6+)
UNBLOCK_LAST = False  # dernier a jouer, coequipier gagnant, on fournit : la plus haute NON maitresse (deblocage) (A/B 09/11)
DEF_LEAD_SHORT = False  # defense avec atout : entamer aussi un PETIT singleton / doubleton annexe (chercher la coupe) (A/B 09/11)
THIRD_HAND_CHEAP = False  # 3e, pas de gagnante sure : la plus PETITE gagnante au lieu de la plus forte (A/B 09/11)
# Signalement 24/11 Petite Misere en Practice -- A/B scripts/petite_misere_ab.py (graines 20261124 + 98000001) :
MIS_DEF_FORCED_HIGH = True  # H1 (promue A/B 25/11, z +16.6 / +19.8) defense misere, declarant gagnant, rien en dessous, plus aucun declarant apres : la plus HAUTE
MIS_DEF_MATE_HIGH = True  # H2 (promue A/B 25/11, z +26.0 / +31.8) defense misere, un defenseur gagne, declarants deja joues : la plus HAUTE de la couleur
MIS_DECL_LEAD_GUARD = False  # H3 (rejetee A/B 25/11, piccolo z -17 / -22) declarant misere, entame : ne pas laisser seche une carte plus haute prenable (doubleton)
# Deduction par l'enchere (utilisateur 2026-10-26 : « en comptant les cartes, en supposant la
# main du coequipier [...] le proposant et l'emballant ont d'office plus d'atout ») : camp
# declarant, quand les atouts non vus moins ceux supposes chez le partenaire = 0, les
# adversaires n'ont plus d'atout (ni coupe ni surcoupe a craindre).
INFER_OPP_TRUMPS = True  # duplicate cloud 40404132860 : +0.015 +-0.007 pt/donne (z 2.3)
# tirer l'atout sans maitresse : l'honneur le plus haut (>= valet) suivi de la carte juste en dessous
# (R-D -> R), plutot que la plus petite. Duplicate cloud 40404703553 (40000 donnes) : +0.291 +-0.017 pt/donne.
TRUMP_LEAD_SEQUENCE = True
DRAW_WITH_LAST_TRUMP = False  # tirer l'atout meme avec son dernier atout (duplicate -0.13 : rejete)
SIDE_LEAD_SEQUENCE = True  # duplicate 40406005024 avec LEAD_PARTNER_SUIT : +0.089 +-0.021 ; entame par defaut hors atout : tete de sequence d'honneurs (R-D, D-V, V-10) de la couleur choisie
LEAD_PARTNER_SUIT = True  # defense : entamer la couleur proposee/emballee par un coequipier
# Demande du 30/10 « adversaires en renom d'atout : garder ses atouts plutot que bruler ceux du
# coequipier ». Ligue 41132837609 : +0.023 +-0.003 (z 6.8), promu ; arreter de tirer a 1 atout restant : +0.001, rejete.
KEEP_TRUMPS_VS_VOID = True  # adversaires sans atout : encaisser ses maitresses avant de faire couper le partenaire
DRAW_STOP_OUTSTANDING = 0  # contrat d'equipe : ne plus tirer quand il reste au plus ce nombre d'atouts adverses
# 15/11 (conseil 14/11, etape 2 ; diag decl 43638797757 : entame d atout emballage decl, PIMC tire l As d atout la ou
# ExpertBot joue a cote) -- A/B, defaut inchange :
DRAW_COUNT_RAW = False  # contrat d equipe, decision de tirer : compter TOUS les atouts non vus (sans retirer ceux supposes chez le partenaire)
# 17/11 (nuit emb_draw2 43927348993+43978150867+44016357303 : PIMC a l entame d atout de l emballeur avec 2 atouts,
# decl +0.249/donne z~45, donnes changees +0.55 ; PIMC joue a cote) -- A/B a35, defauts inchanges :
DRAW_MIN_TRUMPS = 3  # contrat d equipe : ne pas tirer l atout avec moins de ce nombre d atouts en main (s il reste de l annexe)
DRAW_MIN_MASTER_OK = True  # ... sauf avec un atout maitre
# 17/11 soir (conseil ; run 44087687431 emb_def_lead0 confirme : def +0.108/siege z 28.9, donnes changees +0.255 ;
# PIMC entame plus bas qu ExpertBot dans 67 % des paires ; DEF_NT_KEEP_MASTERS naif rejete z -12 le 10/11).
# Defenseur SANS atout, contrat d equipe, 8 cartes ou moins -- A/B a36, defauts inchanges :
DEF0_CASH_MARGIN = None  # n encaisser une maitresse que s il reste >= (adversaires + k) cartes non vues dans la couleur
DEF0_PARTNER_LOW = False  # couleur du coequipier : la plus petite (au lieu de la tete de sequence / la plus haute)
DEF0_LONG_LOW = False  # couleur longue par defaut : la plus petite (pas de tete de sequence)
# Conseil 17/11 nuit (diag 44116701435) : branche renom, PIMC joue la MEME couleur plus HAUT dans 39 % des paires (gap +1.14).
DEF0_RENOM = "high_all"  # defaut depuis A/B a37 (12/12 champs, +0.13..+0.20 pts/donne, z 6.8..10) ; None = plus petite ; "high" = plus haute (late0) ; "master" = maitresse si possible sinon plus petite (late0) ; "high_all" = plus haute, tout defenseur
# "skip" = pas de renom (late0, on passe a la suite) ; "high_cond" = plus haute si un adversaire joue entre moi et le
# coequipier ou s il reste <= 2 atouts non vus (coequipier peut-etre sans atout) -- critique du conseil 17/11 nuit
# Conseil 18/11 apres-midi (diag general 44262105035, base high_all) -- A/B a39, defauts inchanges :
PARTNER_SAFE_LAX = False  # _partner_safe : carte du coequipier >= Dame et <= 1 carte plus haute non vue -> l adversaire ne le bat pas (cible « 3e PREND »)
UNBLOCK_2ND_LOOSE = False  # 2e, coequipier gagnant, <= 3 cartes fournies, choix par defaut = plus petite : la plus haute NON maitresse sous sa carte (cible « 2e laisse »)
DISCARD_RUFFED_SHORT = False  # defausse quand un adversaire gagne le pli en coupant : couleur la plus COURTE (non maitresse), sinon longue
# Conseil 18/11 2e tour (dump coeq_coupe 44335928563 : « fournit 2e/3e coeq gagne laisse nsur coeqb min » RETENUES,
# gap +1.31..+1.50 z 10..15, PIMC joue la plus HAUTE de la couleur par-dessus le coequipier) -- A/B a40 run 44412111730 :
# beat_low ACCEPTE 12/12 champs (+0.09..+0.32/donne z 4.0..10.2), beat ~0 (z -2), high rejete (z +3.5) -> defaut beat_low
COVER_WEAK_PARTNER = "beat_low"  # coequipier gagnant PAS sur, adversaire apres moi, pas de maitresse : None = plus petite ;
# "beat" = plus haute qui bat sa carte ; "beat_low" = idem si sa carte <= 10 ; "high" = plus haute de la couleur
# Conseil 18/11 suite (nuit pimc 44437340894, base pre-a40 : decl emballage « 2e coeq gagne sur M coeqb min/prend »
# gap +3.3..+3.7 z 9..10, « 3e PREND nsur » +2.25 z 13 : PIMC brule la plus HAUTE carte gagnante, garde les petites
# pour rendre la main au coequipier) -- A/B a41 REJETE (run 44488651902, 12/12 champs) : safe2/both -0.42..-1.25/donne
# z -11.5..-31.6 (decl emballage + trou), masters ~0 (0-0.5 % donnes changees) -> defaut None garde :
DECL_OVERTAKE_HIGH = None  # declarant, contrat d equipe, coequipier gagnant : "safe2" = 2e et coequipier SUR -> plus haute
# fournie ; "masters" = je prends avec une carte sure -> la plus HAUTE sure au lieu de la plus petite ; "both" = les deux
# Conseil 20/11 (dump def_lead_ts 44693519485 : PIMC en entame def trou +0.67/siege z 3.5 ; pli 6+ avec 1-2 atouts
# PIMC entame l ATOUT MAITRE la ou ExpertBot joue sa longue/min, gap valide +6.7..+17.8/decision z 3..6) -- A/B a42 :
# A/B a42 ACCEPTE (run 44740273216) : p6_12 +0.08..+0.23/donne z 2.6..6.9 sur 12/12 champs (p2_12/p6_123 equivalents)
DEF_TROU_TRUMP_LEAD = "p6_12"  # defenseur du trou, entame, plus haut atout maitre : "p6_12" = pli 6+ et 1-2 atouts ;
# "p2_12" = pli 2+ et 1-2 atouts ; "p6_123" = pli 6+ et 1-3 atouts
# Conseil 20/11 soir (dump def_ruff2 44759251024 : defenseur 2e en renonce, adversaire gagne, trou/solo ; ExpertBot coupe,
# PIMC defausse sa longue/min ; gap valide +3..+6/decision z 15..75, donnes changees reel +4.17 z 70, pente 0.85 ;
# carte gagnante HONNEUR maitresse : ~1 % d ecarts) -- A/B a43 (DUCK_RUFF_SECOND general rejete -0.18 le 09/11) :
# A/B a43 ACCEPTE (run 44808427558) : low +0.03..+0.12/donne z 1.8..6.3 sur 12/12 champs (solo def +0.68 z 6.2) ; all negatif
DEF_DUCK_RUFF2 = "low"  # defenseur 2e, trou/solo, coequipier apres, carte gagnante adverse hors atout : defausser au lieu
# de couper ; "low" = carte gagnante < dame et pas maitresse ; "nonHM" = sauf honneur (>= dame) maitresse ; "all" = toujours
# Conseil 21/11 (dump def_follow2 44906927444 : defenseur d emballage 2e, fournit, adversaire gagne, je peux battre ;
# reproduit sur 2 moities de graines z > 3) -- A/B a44 REJETE 22/11 (12/12 champs negatifs, keep -0.04..-0.13, top -0.06..-0.23) :
DEF_FOLLOW2 = None  # "keep" = seule gagnante sure = maitresse -> plus petite fournie (ExpertBot prend/topM, PIMC min,
# +0.23..+0.97/decision) ; "top" = pas de gagnante sure -> prendre avec la plus haute (ExpertBot petite, PIMC prend/top,
# +0.26..+0.50) ; "both" = les deux
DECL_DISCARD4 = "low"  # defaut depuis A/B a45 (12/12 champs, +0.029..+0.113 pts/donne, z 4.3..9.5) ; None = ancienne regle
# A/B a45 (pimc --single 22/11, 6 runs 44961682555..44961703337 : +0.799/ecart n 368 z 5.5) : camp
# declarant d emballage, 4e en renonce, coequipier gagne, coupe possible -> defausse dans la couleur la plus COURTE :
# "low" = sa plus petite, "high" = sa plus haute (hors maitresses), "single" = seulement si elle est singleton
DECL_DISCARD_MATE = None  # A/B a46 (cellule emballage decl de SHORT_WHEN_MATE en a45 : +0.096/donne) : camp declarant d emballage,
# coequipier gagne, defausse COURTE (meme sans coupe possible) : "all" = toute position, "last" = 4e seulement
BID_PARAMS = ("SOLO_MARGIN", "RAISE_MARGIN", "RAISE_CAP", "PLAYER_PROPOSAL_MIN", "NO_OVERTAKE", "RUFF_IF_OPP_LATER", "SECOND_HAND_LOW",
              "SECOND_HAND_LOW_DEF", "DISCARD_LONG", "DISCARD_SIDE", "DISCARD_WEAK", "DISCARD_KEEP_MATE", "THIRD_HAND_CHEAP", "UNBLOCK_LAST", "DEF_LEAD_SHORT", "SOLO_DRAW_ALL", "CASH_BEFORE_DRAW", "LAST_LEAD_MASTER", "DUCK_RUFF_SECOND", "RUFF_RISK_VOID_ONLY", "PARTNER_SUIT_TOP_SHORT", "PARTNER_SUIT_HIGH", "DISCARD_SHORT_WHEN_MATE", "RUFF_HIGH_IF_UNSAFE", "NO_OVERTAKE_POS", "DEF_LEAD_SEQ_ANY", "DEF_LEAD_PASSIVE", "NO_RUFF_PARTNER_2ND", "DECL_LEAD_STRONG", "DISCARD_LONG_TOP", "INFER_OPP_TRUMPS", "TRUMP_LEAD_SEQUENCE", "DRAW_WITH_LAST_TRUMP", "SIDE_LEAD_SEQUENCE",
              "LEAD_PARTNER_SUIT", "KEEP_TRUMPS_VS_VOID", "DRAW_STOP_OUTSTANDING",
              "NO_OVERTAKE_POS_SIDE", "DECL_2ND_TAKE_SAFE", "DRAW_NEED_MASTER", "DRAW_COUNT_RAW", "UNBLOCK_2ND", "DEF_NT_KEEP_MASTERS",
              "RAISE_MARGIN_AT", "SOLO_MARGIN_AT", "OPP_SUIT_CAP", "DRAW_MIN_TRUMPS", "DRAW_MIN_MASTER_OK",
              "DEF0_CASH_MARGIN", "DEF0_PARTNER_LOW", "DEF0_LONG_LOW", "DEF0_RENOM",
              "PARTNER_SAFE_LAX", "UNBLOCK_2ND_LOOSE", "DISCARD_RUFFED_SHORT", "COVER_WEAK_PARTNER", "DECL_OVERTAKE_HIGH",
              "DEF_TROU_TRUMP_LEAD", "DEF_DUCK_RUFF2", "DEF_FOLLOW2", "DECL_DISCARD4", "DECL_DISCARD_MATE", "RAISE_ON_TOP", "PAROLE_OPEN")

# Profils CONCURRENTS de l'ExpertBot (utilisateur 2026-10-27 : « mets les regles que je viens
# de te donner en concurrent a l'ExpertBot, pas en remplacement, idem pour toutes les autres
# fois. Le but n'est pas de creer artificiellement le meilleur bot mais de trouver la meilleure
# IA. ») Chaque profil = reglages set_bid_params ; {} = l'ExpertBot. Departage :
# scripts/bot_league.py (duplicate, vrais points). Toute nouvelle regle utilisateur = un
# nouveau profil ici, jamais un changement des defauts.
PROFILES = {
    "expert": {},
    # ExpertBot du 27/10 au 30/10 (tune 40411623914) : emballe des 1 pli sur, sans condition d'atouts
    "expert_tune1027": {"EMBALLER_MIN": 1, "EMBALLER_LONG_TRUMPS": 0, "EMBALLER_SHORT_TRUMPS": 0,
                        "WAIT_BALANCED": False},
    # regles du 27/09 (valeurs d'avant le tune 40411623914)
    "joueur_0927": {"PROPOSE_MIN": 5, "EMBALLER_MIN": 3, "EMBALLER_LONG_TRUMPS": 0, "EMBALLER_SHORT_TRUMPS": 0,
                    "WAIT_BALANCED": False, "ABONDANCE_MIN": 9, "PROPOSER_ASSUMED": 5,
                    "EMBALLER_ASSUMED": 3, "SOLO_MIN_TOP_HONOURS": 2, "RAISE_CAP": 11, "PAROLE_OPEN": False},
    # 27/10 : proposer 6 plis (plancher 5) avec plusieurs grosses figures d'atout comptees en plis
    # reels (R-D-V = 2 : l'As en prend un) ; emballer 4 (plancher 3) avec 5-6 atouts ou 4 dont
    # une figure ; « etre large » (solo au plus bas niveau, deja le cas) ; jamais de bluff ;
    # main moyenne repartie du premier a parler : attendre pour emballer ensuite.
    "joueur_1027": {"PROPOSE_MIN": 6, "PROPOSE_TRUMP_HONOUR_TRICKS": 2, "EMBALLER_MIN": 4,
                    "EMBALLER_LONG_TRUMPS": 5, "EMBALLER_SHORT_TRUMPS": 4, "WAIT_BALANCED": True,
                    "ABONDANCE_MIN": 9, "PROPOSER_ASSUMED": 5, "EMBALLER_ASSUMED": 3,
                    "SOLO_MIN_TOP_HONOURS": 2, "RAISE_CAP": 11, "PAROLE_OPEN": False},
    # 12/11 (12e conseil) : champ NON ExpertBot -- humains bruites et adversaires de l Acte I (mesure seule)
    "bruite10": {"BID_SLIP": 0.10, "PLAY_SLIP": 0.05},
    "bruite25": {"BID_SLIP": 0.25, "PLAY_SLIP": 0.15},
    "acte1": {"SOLO_MARGIN": 1, "RAISE_MARGIN": 1, "RAISE_CAP": 8, "EMBALLER_MIN": 5, "SOLO_MIN": 7, "PAROLE_OPEN": False},
    # ExpertBot du 30/10 avant la regle du renom d'atout
    "expert_emb1027": {"KEEP_TRUMPS_VS_VOID": False},
    # ExpertBot jusqu au 09/11 : defausse dans la couleur la plus courte (se mettre en renom)
    "expert_defausse_courte": {"DISCARD_LONG": False},
    # ExpertBot jusqu au 09/11 matin : derniere entame = la plus petite carte meme avec une maitresse
    "expert_derniere_entame_basse": {"LAST_LEAD_MASTER": False},
    # ExpertBot jusqu au 09/11 : risque de coupe a l entame aussi estime par le compte (enchere, longueurs)
    "expert_risque_coupe_compte": {"RUFF_RISK_VOID_ONLY": None},
    # ExpertBot jusqu au 09/11 : couleur du coequipier entamee par la petite
    "expert_coequipier_petite": {"PARTNER_SUIT_HIGH": False},
    # ExpertBot jusqu au 09/11 : depasse le coequipier non sur aussi en 2e position
    "expert_depasse_2e": {"NO_OVERTAKE_POS": ()},
    # ExpertBot du 08/11 (avant les 4 regles de jeu du 09/11) : mesure du gain cumule
    "expert_0811": {"DISCARD_LONG": False, "LAST_LEAD_MASTER": False, "RUFF_RISK_VOID_ONLY": None, "PARTNER_SUIT_HIGH": False,
                    "NO_OVERTAKE_POS": ()},
}
# Adversaires de l'Acte I du roguelike (demande du 30/10) : difficulte, pas un concurrent de la ligue.
# scripts/act1_bid_audit.py, run 41132837609 : joueur simule +0.892 contre -0.062 face a l'ExpertBot.
ACT1_BID_PARAMS = {"SOLO_MARGIN": 1, "RAISE_MARGIN": 1, "RAISE_CAP": 8, "EMBALLER_MIN": 5, "SOLO_MIN": 7,
                   "PAROLE_OPEN": False}  # passe parole elargi non mesure a l'Acte I
# Acte I seul, en plus (decision utilisateur 22/11, whist-4-it b663bd2 ACT1_PARTNER_PARAMS) : les bots emballent la
# proposition du JOUEUR (siege 0) au seuil normal, entre eux toujours 5. Runs 45064927446 + 45060631767.
ACT1_PARTNER_PARAMS = {"PLAYER_PROPOSAL_MIN": 3}
# Plis pour emballer une proposition du siege 0 (le joueur du roguelike), -1 = EMBALLER_MIN. Lu seulement par
# l'emballage d'entree de choose_bid (attente, bascule en solo, specialite des elites : EMBALLER_MIN).
PLAYER_PROPOSAL_MIN = -1


def set_bid_params(params):
    """Fixe des reglages du module (dict partiel de constantes en MAJUSCULES,
    BID_PARAMS ou seuils d'enchere ; {} = defauts). Mesure seule
    (scripts/expert_bid_ab.py, scripts/expert_tune.py)."""
    g = globals()
    for k, v in _BID_DEFAULTS.items():
        if k not in params:
            g[k] = v
    for k, v in params.items():
        if k not in _BID_DEFAULTS:
            _BID_DEFAULTS[k] = g[k]
        g[k] = v


# --- evaluation de main ------------------------------------------------------

_BID_DEFAULTS = {k: globals()[k] for k in BID_PARAMS}


def _ranks(hand, suit):
    return sorted((rank_of(c) for c in hand if suit_of(c) == suit), reverse=True)


def _top_sequence(ranks, top=ACE):
    n = 0
    while top - n in ranks:
        n += 1
    return n


def side_suit_tricks(ranks):
    """As et series quasi garanties : A=1, A-R=2, A-R-D=3... ; R-D-V sans
    l'as = 2 (l'as en prend un)."""
    n = _top_sequence(ranks, ACE)
    if n:
        return n
    k = _top_sequence(ranks, KING)
    return max(0, k - 1)


def trump_tricks(ranks):
    """Figures d'atout gardees (A ; R si 2+ atouts ; D si 3+ ; V si 4+)
    plus la longueur au-dela de 3 atouts, plafonne a la longueur."""
    length = len(ranks)
    honors = sum(1 for r, guard in ((ACE, 1), (KING, 2), (QUEEN, 3), (JACK, 4)) if r in ranks and length >= guard)
    small = length - honors
    return min(length, honors + min(small, max(0, length - 3)))


def _honours(ranks, top=(ACE, KING, QUEEN, JACK)):
    return sum(1 for r in top if r in ranks)


def solo_suit_ok(hand, suit, level):
    """Ecole du whist : un solo ne part pas d'une longue sans honneurs, une
    abondance (9+) demande trois honneurs a l'atout."""
    ranks = _ranks(hand, suit)
    if len(ranks) < SOLO_MIN_LENGTH or _honours(ranks, (ACE, KING, QUEEN)) < SOLO_MIN_TOP_HONOURS:
        return False
    return level < ABONDANCE_MIN or _honours(ranks) >= ABONDANCE_MIN_HONOURS


def propose_suit_ok(hand, suit):
    ranks = _ranks(hand, suit)
    return (len(ranks) >= PROPOSE_MIN_LENGTH and _honours(ranks) >= PROPOSE_MIN_HONOURS
            and trump_honour_tricks(ranks) >= PROPOSE_TRUMP_HONOUR_TRICKS)


def trump_honour_tricks(ranks):
    """Plis reels des figures d'atout, compte de l'utilisateur (27/10) : ce
    qu'on gagne et perd vraiment -- R-D-V = 2 (l'As adverse en prend un),
    A-D-V = 2, A-R = 2, A seul = 1. Figures tenues moins les figures
    manquantes au-dessus de la plus basse tenue, au moins la sequence
    depuis l'As."""
    held = [r for r in (ACE, KING, QUEEN, JACK) if r in ranks]
    if not held:
        return 0
    missing = sum(1 for r in (ACE, KING, QUEEN, JACK) if r > held[-1] and r not in ranks)
    return max(_top_sequence(ranks, ACE), len(held) - missing)


def emballer_suit_ok(hand, suit):
    """5-6 atouts (meme petits), ou 4 avec au moins une figure."""
    ranks = _ranks(hand, suit)
    return len(ranks) >= EMBALLER_LONG_TRUMPS or (len(ranks) >= EMBALLER_SHORT_TRUMPS and _honours(ranks) >= 1)


def balanced_average(hand):
    """Main moyenne assez repartie : pas de couleur de plus de 4 cartes ni de
    chicane, et au moins 3 plis surs dans sa meilleure couleur (de quoi
    emballer une proposition)."""
    lengths = [len(_ranks(hand, s)) for s in range(NUM_SUITS)]
    return max(lengths) <= 4 and min(lengths) >= 1 and max(
        estimate_tricks(hand, s) for s in range(NUM_SUITS)) >= EMBALLER_MIN


def misere_slack(hand):
    """Ecole du whist : en misere, chaque couleur doit etre « ecoulable de
    bas en haut » (une couleur de quatre cartes commencant par le 2 est une
    securite ; « une couleur de trois cartes dont la plus basse est le 6 »,
    un Roi « non accompagne », une couleur de deux cartes hautes ne le sont
    pas). Mesure : la i-eme plus petite carte d'une couleur (rang 0 = le 2)
    comparee a l'echelle 2-4-6-8... -> max(rang - 2i) sur toute la main.
    Plus c'est bas, plus la main passe sous les autres ; une chicane ne
    coute rien. -1 pour une main vide."""
    return _slack_cached(tuple(sorted(hand)))


@functools.lru_cache(maxsize=131072)
def _slack_cached(hand):
    return max(_suit_slack(sorted(_ranks(hand, s))) for s in range(NUM_SUITS))


def _suit_slack(ascending_ranks):
    return max((r - 2 * i for i, r in enumerate(ascending_ranks)), default=-1)


def _petite_ok(hand):
    """Un seul ecart peut-il rendre la main ecoulable ? Il ne corrige qu'UNE
    couleur : au plus une couleur hors seuil, et une de ses cartes a ecarter."""
    th = MISERE_SLACK_MAX["petite"]
    suits = [sorted(_ranks(hand, s)) for s in range(NUM_SUITS)]
    bad = [r for r in suits if _suit_slack(r) > th]
    if not bad:
        return True
    if len(bad) > 1:
        return False
    r = bad[0]
    return any(_suit_slack(r[:j] + r[j + 1:]) <= th for j in range(len(r)))


def _piccolo_ok(hand):
    """Un As prend le pli obligatoire, le reste de la main est ecoulable."""
    return any(rank_of(a) == ACE and misere_slack([c for c in hand if c != a]) <= MISERE_SLACK_MAX["piccolo"]
               for a in hand)


# Seuils d'ecart par contrat negatif, CALIBRES le 27/09 sur 150 000 donnes
# (declarant seul, 4 sieges ExpertBot) : etalee <= 2 -> 90 % de reussite,
# grande <= 3 -> 75 %, petite <= 3 apres l'ecart -> 70 %, piccolo (un As +
# reste <= 4) -> 60 a 77 %. Au-dela, sous 50 % : le bareme est symetrique
# (gain = perte), une misere a moins de 50 % coute des points.
MISERE_SLACK_MAX = {"etalee": 2, "grande": 3, "petite": 3, "piccolo": 4}


def best_misere_discard(hand):
    """Petite misere : l'ecart qui laisse la main la plus ecoulable (Ecole :
    « supprimer la carte la plus dangereuse : le singleton haut avant
    tout »)."""
    return min(hand, key=lambda c: (misere_slack([x for x in hand if x != c]), -rank_of(c)))


def misere_kinds_for(hand):
    """Contrats negatifs que la main porte, du mieux paye au moins paye
    (ordre inverse de engine/scoring.py:MISERE_ORDER)."""
    return _misere_kinds_cached(tuple(sorted(hand)))


@functools.lru_cache(maxsize=65536)
def _misere_kinds_cached(hand):
    slack = misere_slack(hand)
    kinds = []
    if slack <= MISERE_SLACK_MAX["etalee"]:  # « main mathematiquement imprenable »
        kinds.append("etalee")
    if slack <= MISERE_SLACK_MAX["grande"]:
        kinds.append("grande")
    # piccolo : « une seule levee maitrisable et rien d'autre de dangereux »
    # -- un As prend le pli obligatoire (A-R = deux prises ; sans prenante,
    # zero pli fait chuter aussi)
    if _piccolo_ok(hand):
        kinds.append("piccolo")
    if _petite_ok(hand):
        kinds.append("petite")
    return tuple(kinds)


def misere_fits(hand, kind):
    """`kind` in misere_kinds_for(hand), en ne calculant que le necessaire
    (le tirage des mains de misere de scripts/train.py en teste beaucoup)."""
    if kind in ("etalee", "grande"):
        return misere_slack(hand) <= MISERE_SLACK_MAX[kind]
    if kind == "piccolo":
        return _piccolo_ok(hand)
    return _petite_ok(hand)


def misere_danger_score(hand):
    """Cle de tri des declarants de misere plausibles (scripts/train.py) :
    l'ecart apres le meilleur ecart."""
    return misere_slack([c for c in hand if c != best_misere_discard(hand)])


def _entry_emballer_min(bidding, suit):
    """emballer_min, sauf pour la proposition du siege 0 si PLAYER_PROPOSAL_MIN >= 0 (WhistExpertBot._best_scored
    player_min, whist-4-it b663bd2) : meme +1 par niveau d'entree."""
    if PLAYER_PROPOSAL_MIN >= 0 and bidding.pending_proposals.get(suit) == 0:
        return emballer_min(bidding, suit) - EMBALLER_MIN + PLAYER_PROPOSAL_MIN
    return emballer_min(bidding, suit)


def emballer_min(bidding, suit):
    """Plis surs exiges pour emballer `suit` : EMBALLER_MIN au niveau 8, +1
    par niveau d'entree au-dessus (regle 2026-09-29, voir
    Bidding.emballage_entry_level)."""
    return EMBALLER_MIN + (bidding.emballage_entry_level(suit) - EMBALLAGE_MIN_LEVEL)


def estimate_tricks(hand, trump):
    return _estimate_cached(tuple(sorted(hand)), trump)


@functools.lru_cache(maxsize=65536)
def _estimate_cached(hand, trump):
    total = 0
    for s in range(NUM_SUITS):
        ranks = _ranks(hand, s)
        total += trump_tricks(ranks) if s == trump else side_suit_tricks(ranks)
    return total


# --- enchere -----------------------------------------------------------------

RAISE_TO = "raise_to"  # saut du proposeur en passe parole (hors ids d'action)
KEEP_TROU = ("keep",)  # membre du Trou interroge : le garder (Bidding.keep_trou, hors ids d'action)
RAISE_KIND = "raise_kind"  # saut vers un negatif plus haut (87c39f4, hors ids d'action)


def apply_choice(bidding, seat, choice):
    """Applique une decision : id d'action, (RAISE_TO, niveau) ou (RAISE_KIND, misere)."""
    if isinstance(choice, tuple):
        if choice == KEEP_TROU:
            return bidding.keep_trou(seat)
        if choice[0] == RAISE_KIND:
            return bidding.apply_raise_misere_to(seat, choice[1])
        return bidding.apply_raise_to(seat, choice[1])
    return bidding.apply(seat, choice)


def parole_rule(bidding, seat, hand, choice):
    """Passe parole de l'ExpertBot, a appliquer a la decision FINALE (apres bid_route.route) ; `choice` sinon.
    Emballeur : passer la parole au lieu de se coucher. Proposeur a qui on la passe : plus petit niveau devant, si
    ses plis + ceux montres par l'emballeur (niveau - 5) le portent, sinon se coucher ; ni RAISE_CAP ni reseau."""
    ci = bidding.lie_contract_index[seat]
    if not PAROLE_OPEN or ci == -1:
        return choice
    c = bidding.contracts[ci]
    if c.get("parole_pending") and c["declarer"] == seat:
        target = _raise_target(bidding, c)
        if target <= EMBALLAGE_MAX_LEVEL and estimate_tricks(hand, c["suit"]) + c["level"] - 5 >= target:
            raised = _raise(bidding, seat, c, target)
            return ACTION_PASS if raised is None else raised
        return ACTION_PASS
    if choice == ACTION_PASS and bidding.can_pass_parole(seat) and _raise_target(bidding, c) <= EMBALLAGE_MAX_LEVEL:
        return ACTION_PASS_PAROLE
    return choice


def apply_bid(bidding, seat, hand, parole=True):
    """Decide ET applique ; -> la decision (id d'action, (RAISE_TO, niveau) ou (RAISE_KIND, misere)).
    `parole` False : sans parole_rule (jokers et fixtures d'avant le 29/12)."""
    choice = choose_bid(bidding, seat, hand)
    if parole:
        choice = parole_rule(bidding, seat, hand, choice)
    ok = apply_choice(bidding, seat, choice)
    if not ok:
        raise AssertionError("ExpertBot : enchere illegale %r siege %d" % (choice, seat))
    return choice


def _slip(p, key):
    import random as _random
    r = _random.Random(hash(key) & 0xFFFFFFFF)
    return r if r.random() < p else None


def trou_overbid(hand, is_declarer):
    """Annonce d'un membre du Trou au-dessus de lui, ou None (le garder). Seules les annonces qui passent le critere sur
    les 2 graines (docs/mesures/trou-surenchere-20261226.md) : abondance 10 a 11 plis estimes, 11 a 12 plis pour le
    joueur aux As seulement ; misere etalee pour le bouche-trou."""
    # l'honneur et la longueur d'abord : des series annexes egalent parfois la longue en plis estimes
    est, suit = max(((estimate_tricks(hand, s), s) for s in range(NUM_SUITS) if solo_suit_ok(hand, s, 10)), default=(0, 0))
    level = 11 if is_declarer and est >= 12 else 10
    if est > level:
        return next(a for a in range(NUM_BID_ACTIONS)
                    if bid_action_to_dict(a) == {"action": "abondance", "suit": suit, "level": level})
    if not is_declarer and "etalee" in misere_kinds_for(hand):
        return next(a for a in range(NUM_BID_ACTIONS) if bid_action_to_dict(a) == {"action": "misere", "kind": "etalee"})
    return None


def trou_speakers(trou, hands):
    """Bots a interroger (Bidding.seed_trou(asked)) : ceux qui ont une annonce ; les autres restent muets, comme mesure."""
    return tuple(trou[r] for r in ("declarer", "partner") if trou_overbid(hands[trou[r]], r == "declarer") is not None)


def choose_bid(bidding, seat, hand):
    ci = bidding.lie_contract_index[seat]
    if ci != -1 and bidding.contracts[ci]["type"] == "trou" and bidding.trou_voice[seat] == TROU_ASKED:
        above = trou_overbid(hand, seat == bidding.contracts[ci]["declarer"])
        if above is not None and above in legal_action_ids_with_hand(bidding, seat, hand):
            return above
    if bidding.can_keep_trou(seat):  # whist_expert_bot.gd::decide_bid_action
        return KEEP_TROU
    choice = _choose_bid_core(bidding, seat, hand)
    if BID_SLIP <= 0:
        return choice
    legal = legal_action_ids_with_hand(bidding, seat, hand)
    r = _slip(BID_SLIP, (1, seat, tuple(sorted(hand)), tuple(sorted(legal))))
    if r is None:
        return choice
    if choice in (ACTION_PASS, ACTION_WAIT):
        low = [a for a in legal if bid_action_to_dict(a)["action"] in ("propose", "emballer")
               or (bid_action_to_dict(a)["action"] == "solo" and bid_action_to_dict(a)["level"] <= 7)]
        return r.choice(low) if low else choice
    return ACTION_PASS if ACTION_PASS in legal else choice


def _choose_bid_core(bidding, seat, hand):
    """-> un id d'action d'enchere TOUJOURS legal (legal_action_ids_with_hand),
    ou (RAISE_TO, niveau) pour le saut du proposeur en passe parole,
    ou (RAISE_KIND, misere) pour un saut vers un negatif plus haut."""
    legal = legal_action_ids_with_hand(bidding, seat, hand)
    if not legal:
        raise ValueError("aucune action legale pour le siege %d" % seat)
    infos = {a: bid_action_to_dict(a) for a in legal}
    by_kind = {}
    for a, info in infos.items():
        by_kind.setdefault(info["action"], []).append((a, info))

    ci = bidding.lie_contract_index[seat]
    if ci != -1:
        return _respond_to_outbid(bidding, seat, hand, bidding.contracts[ci], legal, by_kind)

    restricted = bidding.solo_only_suit[seat]
    if restricted is not None:  # partenaire d'emballage parti : solo dans cette couleur ou rien
        return _cheapest_solo(by_kind, estimate_tricks(hand, restricted), restricted, hand) or ACTION_PASS

    # abondance d'entree (ajout valide) : la proposer serait brader la main
    for s in range(NUM_SUITS):
        est = estimate_tricks(hand, s)
        if est >= ABONDANCE_MIN:
            choice = _cheapest_solo(by_kind, est, s, hand, families=("abondance", "solo_chelem"))
            if choice is not None:
                return choice
    # 1. emballer une proposition si >= 3 plis (+1 par niveau au-dessus de 8 :
    #    l'emballage part au plus petit niveau qui depasse l'enchere en tete)
    options = [(estimate_tricks(hand, info["suit"]), a, _entry_emballer_min(bidding, info["suit"]))
               for a, info in by_kind.get("emballer", [])]
    options = [o[:2] for o in options if o[0] >= o[2] and emballer_suit_ok(hand, infos[o[1]]["suit"])
               and bidding.emballage_entry_level(infos[o[1]]["suit"]) <= RAISE_CAP]
    if options:
        return max(options)[1]
    # 2. proposer si >= 5 plis
    options = [(estimate_tricks(hand, info["suit"]), a) for a, info in by_kind.get("propose", [])
               if propose_suit_ok(hand, info["suit"])]
    options = [o for o in options if o[0] >= PROPOSE_MIN or (
        PROPOSE_LONG_TRUMPS and o[0] >= PROPOSE_LONG_MIN
        and len(_ranks(hand, infos[o[1]]["suit"])) >= PROPOSE_LONG_TRUMPS)]
    if options:
        return max(options)[1]
    # 3. solo si >= 6 plis (seconde priorite)
    best = _best_solo(by_kind, hand)
    if best is not None:
        return best
    # 3b. main moyenne repartie, premier a parler : attendre pour emballer ensuite
    if WAIT_BALANCED and "wait" in by_kind and balanced_average(hand):
        return ACTION_WAIT
    # 4. misere (Ecole du whist)
    choice = _misere_choice(bidding, by_kind, hand)
    if choice is not None:
        return choice
    return ACTION_PASS


def _best_solo(by_kind, hand, exclude_suit=None):
    best = None
    for s in range(NUM_SUITS):
        if s == exclude_suit:
            continue
        est = estimate_tricks(hand, s)
        if est >= SOLO_MIN:
            choice = _cheapest_solo(by_kind, est, s, hand)
            if choice is not None and (best is None or est > best[0]):
                best = (est, choice)
    return best[1] if best is not None else None


def _colour_announced(bidding):
    return bool(bidding.pending_proposals) or any(c["type"] in ("emballage", "solo") for c in bidding.contracts)


def _misere_choice(bidding, by_kind, hand):
    """La misere la mieux payee que la main porte (misere_kinds_for), parmi
    les legales. « On n'ouvre pas la parole avec une misere : on repond a
    la couleur annoncee par un autre joueur » -> attendre (wait) si
    possible tant qu'aucune couleur n'a ete annoncee ; sinon l'annoncer
    quand meme plutot que de se coucher pour de bon."""
    offered = {info["kind"]: a for a, info in by_kind.get("misere", [])}
    kinds = [k for k in misere_kinds_for(hand) if k in offered and (not RAISE_ON_TOP or misere_on_top(bidding, k))]
    if not kinds:
        return None
    if not _colour_announced(bidding) and "wait" in by_kind:
        return ACTION_WAIT
    return offered[kinds[0]]


def _cheapest_solo(by_kind, est, suit, hand, families=("solo", "abondance", "solo_chelem")):
    """Plus petit niveau legal <= plis estimes dans la couleur, ou None
    (couleur d'atout conforme a l'Ecole du whist, voir solo_suit_ok)."""
    if est < SOLO_MIN:
        return None
    choices = []
    for fam in families:
        for a, info in by_kind.get(fam, []):
            level = info.get("level", 13)
            if info["suit"] == suit and level + SOLO_MARGIN + SOLO_MARGIN_AT.get(level, 0) <= est and solo_suit_ok(hand, suit, level):
                choices.append((level, a))
    return min(choices)[1] if choices else None


def _opp_suits(bidding, team):
    """Couleurs annoncees par les sieges hors de `team` (propositions, emballages, solos)."""
    suits = {bidding.own_suit[s] for s in range(4) if s not in team and bidding.own_suit[s] is not None}
    for k in bidding.contracts:
        if k["type"] in ("emballage", "solo") and k["declarer"] not in team and k.get("partner") not in team:
            suits.add(k["suit"])
    return suits


def _raise_estimate(bidding, hand, c):
    """Plis estimes pour une relance du contrat `c` (regle OPP_SUIT_CAP, voir plus haut)."""
    own = estimate_tricks(hand, c["suit"])
    if OPP_SUIT_CAP is None:
        return own
    for s in _opp_suits(bidding, {c["declarer"], c.get("partner", c["declarer"])}) - {c["suit"]}:
        own -= max(0, side_suit_tricks(_ranks(hand, s)) - OPP_SUIT_CAP)
    return own


def misere_on_top(bidding, kind):
    """Annoncer (ou rejoindre) cette misere depasse-t-il tout le reste ?"""
    return bidding._outranks_everything_live({"type": "misere", "kind": kind}, may_join=True)


def _raise_target(bidding, c):
    """Plus petit niveau de relance de `c` au-dessus du contrat en tete ; 99 si aucun."""
    if not RAISE_ON_TOP:
        return c.get("level", 0) + 1
    floor = max((bidding._score(o) for o in bidding._live_contracts() if o is not c), default=-1)
    return next((lv for lv in range(c["level"] + 1, EMBALLAGE_MAX_LEVEL + 1)
                 if bidding._score({**c, "level": lv}) > floor), 99)


def _raise(bidding, seat, c, target):
    """La relance vers `target`, ou None si elle est illegale."""
    if not bidding.can_raise_to(seat, target):
        return None
    return ACTION_RAISE if target == c["level"] + 1 else (RAISE_TO, target)


def _respond_to_outbid(bidding, seat, hand, c, legal, by_kind):
    """Le contrat de ce siege vient d'etre depasse (ou la parole lui est
    passee) : relancer d'un pli si la main le porte, sinon passer."""
    if c["type"] == "misere":
        # « misere surencherie » : monter au premier negatif au-dessus que la main
        # porte (whist_expert_bot.gd 87c39f4 : saut direct, pas seulement le suivant)
        above = negatives_above(c["kind"])
        if ACTION_RAISE in legal:
            kinds = misere_kinds_for(hand)
            for k in above:
                if k in kinds and (not RAISE_ON_TOP or misere_on_top(bidding, k)):
                    return ACTION_RAISE if k == above[0] else (RAISE_KIND, k)
        return ACTION_PASS
    if c["type"] == "trou":
        return ACTION_PASS  # jamais relancable
    target = _raise_target(bidding, c)
    if c["type"] == "emballage":
        own = estimate_tricks(hand, c["suit"])
        raise_own = _raise_estimate(bidding, hand, c)
        if seat == c["spokesperson"]:
            team = raise_own + PROPOSER_ASSUMED
            # Ecole : l'emballeur surencheri peut lacher son emballage pour un
            # solo ailleurs, « a condition que sa main justifie reellement ce
            # Solo » -- prefere a une relance dans une couleur ou il n'a rien
            solo = _best_solo(by_kind, hand, exclude_suit=c["suit"])
            if solo is not None and own < EMBALLER_MIN + (target - 8):
                return solo
            if ACTION_RAISE in legal and team >= target + _raise_margin("emballage", target) and target <= RAISE_CAP:
                return _raise(bidding, seat, c, target)
            if solo is not None:
                return solo
            if ACTION_PASS_PAROLE in legal and team == target - 1:
                return ACTION_PASS_PAROLE
            return ACTION_PASS
        # proposeur, parole passee : l'emballeur a montre (niveau - 5) plis ;
        # une seule decision -> sauter directement au niveau que l'equipe porte
        # (il ne passe parole que s'il manque un pli pour depasser : il a montre `target - 1`)
        shown = target - 1 if PAROLE_ASSUMED is None else PROPOSER_ASSUMED + PAROLE_ASSUMED
        team = min(EMBALLAGE_MAX_LEVEL, PAROLE_CAP or RAISE_CAP, raise_own + (shown - PROPOSER_ASSUMED) - RAISE_MARGIN)
        while team >= target and RAISE_MARGIN_AT.get(("emballage", team), 0) and (
                raise_own + (shown - PROPOSER_ASSUMED) - _raise_margin("emballage", team) < team):
            team -= 1
        if team >= target and bidding.can_raise_to(seat, team):
            return (RAISE_TO, team)
        return ACTION_PASS
    own = _raise_estimate(bidding, hand, c)
    if own >= target + _raise_margin("solo", target) and target <= RAISE_CAP:
        choice = _raise(bidding, seat, c, target)
        if choice is not None:
            return choice
    return ACTION_PASS


# --- vue publique du jeu de la carte ----------------------------------------

def mirror_card(card):
    """La carte de rang miroir (2 <-> As) : ordre des rangs inverse (Inversion)."""
    return suit_of(card) * 13 + 12 - rank_of(card)


class PublicView:
    """Tout ce que le siege `seat` a le droit de savoir. Construite depuis un
    moteur de jeu (TeamTrumpDeal / LoneDeclarerDeal) sans jamais copier les
    mains des autres."""

    def __init__(self, game, seat, seen=None):
        """`seen` (jokers, lot 1 du 31/10) : ce que les regles changent pour ce
        pli, {"trump": atout effectif, "legal": cartes jouables, "inverted": bool}.
        Inverse : la plus faible de la demandee gagne, le plus faible atout si l'on
        coupe (0e9a) -> tout est lu en rangs miroirs, atout garde (whist_expert_bot.gd
        87c39f4), et le jeu reste le meme ; choose_card rend la vraie carte.
        None = jeu classique, rien ne change."""
        self.seat = seat
        self.hand = list(game.hands[seat])
        self.trump = game.trump_suit if seen is None else seen["trump"]
        self.mirrored = bool(seen and seen.get("inverted"))
        self.contract = game.public_contract()
        self.bid_summary = game.bid_summary
        self.play_log = list(game.play_log)
        self.current_trick = list(game.current_trick)
        self.discard_phase = bool(getattr(game, "pending_discards", None))
        declarers = set(self.contract["declarers"])
        if self.contract["partner"] is not None:
            declarers.add(self.contract["partner"])
        self.declarer_side = declarers
        self.is_misere = self.contract["type"] == "misere"
        self.kind = self.contract.get("kind")
        self.team_contract = self.contract["partner"] is not None
        self.legal = (list(seen["legal"]) if seen and seen.get("legal") is not None
                      else [c for c, ok in enumerate(game.legal_action_mask(seat)) if ok])
        # misere etalee : les mains des declarants sont PUBLIQUES (regle du jeu)
        self.revealed = ({d: list(game.hands[d]) for d in self.contract["declarers"]}
                         if getattr(game, "reveal_declarer_hands", False) else {})
        for d in getattr(game, "exposed", ()):  # roguelike : Cartes sur Table (WhistExpertBot._revealed)
            self.revealed[d] = list(game.hands[d])
        for d, s in getattr(game, "exposed_suits", ()):  # une couleur seulement (Cartes sur Table3) : cle (siege, couleur)
            self.revealed[(d, s)] = [c for c in game.hands[d] if suit_of(c) == s]
        if self.mirrored:
            self.hand = [mirror_card(c) for c in self.hand]
            self.legal = [mirror_card(c) for c in self.legal]
            self.play_log = [(s, mirror_card(c)) for s, c in self.play_log]
            self.current_trick = [(s, mirror_card(c)) for s, c in self.current_trick]
            self.revealed = {d: [mirror_card(c) for c in h] for d, h in self.revealed.items()}
        self._analyse()

    def teammates(self, seat):
        """Coequipiers de `seat` (hors lui-meme). Misere : chaque declarant
        est seul ; les autres forment la defense."""
        if seat in self.declarer_side:
            if self.is_misere:
                return set()
            return self.declarer_side - {seat}
        return set(range(NUM_PLAYERS)) - self.declarer_side - {seat}

    def _analyse(self):
        self.void = [[False] * NUM_SUITS for _ in range(NUM_PLAYERS)]
        self.tricks_won = [0] * NUM_PLAYERS
        self.played = set()
        self.trumps_played_by = [0] * NUM_PLAYERS
        for seat, card in self.play_log:
            self.played.add(card)
            if self.trump is not None and suit_of(card) == self.trump:
                self.trumps_played_by[seat] += 1
        # renoms : relire pli par pli
        for i in range(0, len(self.play_log), NUM_PLAYERS):
            chunk = self.play_log[i:i + NUM_PLAYERS]
            led = suit_of(chunk[0][1])
            for seat, card in chunk[1:]:
                if suit_of(card) != led:
                    self.void[seat][led] = True
            if len(chunk) == NUM_PLAYERS:
                self.tricks_won[trick_winner(chunk, self.trump)] += 1
        mine = set(self.hand)
        self.unseen = [c for c in range(52) if c not in self.played and c not in mine]

    # --- comptes -------------------------------------------------------

    def unseen_in(self, suit):
        return [c for c in self.unseen if suit_of(c) == suit]

    def is_master(self, card):
        """Aucune carte non vue de la couleur ne la bat."""
        return all(rank_of(c) < rank_of(card) for c in self.unseen_in(suit_of(card)))

    def may_hold(self, seat, suit):
        if seat == self.seat or self.void[seat][suit] or not self.unseen_in(suit):
            return False
        if (INFER_OPP_TRUMPS and suit == self.trump and self.seat in self.declarer_side
                and seat not in self.declarer_side and self.opponent_trumps_outstanding() == 0):
            return False
        return True

    def may_ruff(self, seat, suit):
        return (self.trump is not None and suit != self.trump and self.void[seat][suit]
                and self.may_hold(seat, self.trump))

    def partner_trumps_estimate(self, partner):
        """Longueur d'atout restante supposee du partenaire d'emballage :
        5 s'il a propose l'atout, 3 s'il l'a emballe, moins ce qu'il a joue."""
        if self.void[partner][self.trump]:
            return 0
        entry = self.bid_summary[partner] if self.bid_summary else None
        start = EMBALLER_ASSUMED
        if entry is not None and entry["proposed"][self.trump]:
            start = PROPOSER_TRUMPS_ASSUMED
        return max(0, min(start - self.trumps_played_by[partner], len(self.unseen_in(self.trump))))

    def opponent_trumps_outstanding(self):
        unseen = len(self.unseen_in(self.trump))
        for mate in self.teammates(self.seat):
            unseen -= self.partner_trumps_estimate(mate)
        return max(0, unseen)

    def opponents(self):
        mates = self.teammates(self.seat)
        return [s for s in range(NUM_PLAYERS) if s != self.seat and s not in mates]

    def still_to_play(self):
        started = len(self.current_trick)
        leader = self.current_trick[0][0] if self.current_trick else self.seat
        return [(leader + i) % NUM_PLAYERS for i in range(started + 1, NUM_PLAYERS)]

    def proposed_long(self, seat, suit):
        """Annonce publique : a propose/emballe cette couleur -> long."""
        if not self.bid_summary:
            return False
        e = self.bid_summary[seat]
        return e["proposed"][suit] or e["emballed"][suit]


# --- jeu de la carte -----------------------------------------------------------

def _lowest(cards):
    return min(cards, key=rank_of)


def _highest(cards):
    return max(cards, key=rank_of)


def decide_trou_atout(hand, anchor_suit):
    """Couleur visee par le bouche-trou (game/whist_expert_bot.gd::
    decide_trou_atout) : l'ancre joue a 8 plis, une autre couleur a 9 --
    +1 pli exige ailleurs. Egalite -> la premiere couleur (ordre 0..3)."""
    return max(range(NUM_SUITS), key=lambda s: (estimate_tricks(hand, s) - (0 if s == anchor_suit else 1), -s))


def trou_opening_card(hand, anchor_card):
    """Entame du bouche-trou, qui FIXE le Trou (regle du 2026-10-01) --
    miroir de net/whist_table.gd::_bot_trou_opening_card : couleur de
    decide_trou_atout (l'ancre si la main n'en a pas), puis la carte
    d'ancrage si elle est de cette couleur (8 plis), sinon la plus haute
    carte de la couleur (9 plis)."""
    suit = decide_trou_atout(hand, suit_of(anchor_card))
    in_suit = [c for c in hand if suit_of(c) == suit]
    if not in_suit:
        in_suit = [c for c in hand if suit_of(c) == suit_of(anchor_card)]
    if anchor_card in in_suit:
        return anchor_card
    return _highest(in_suit)


def choose_card(game, seat, seen=None):
    if getattr(game, "trou_pending", lambda: False)() and seat == game.partner:
        return trou_opening_card(game.hands[seat], game.anchor_card)
    v = PublicView(game, seat, seen)
    if PLAY_SLIP > 0 and len(v.legal) > 1:
        r = _slip(PLAY_SLIP, (2, seat, tuple(sorted(game.hands[seat])), tuple(sorted(v.legal))))
        if r is not None:
            card = r.choice(sorted(v.legal))
            return mirror_card(card) if v.mirrored else card
    card = _choose(v)
    return mirror_card(card) if v.mirrored else card


def _choose(v):
    if len(v.legal) == 1:
        return v.legal[0]
    if v.discard_phase:
        return _discard_phase(v)
    if v.is_misere:
        if v.seat in v.declarer_side:
            return _misere_declarer(v)
        return _misere_defense(v)
    if not v.current_trick:
        return _lead(v)
    return _follow(v)


def _discard_phase(v):
    """Ecart de la petite misere. Declarant (Ecole du whist) : « l'ecart
    sert a supprimer la carte la plus dangereuse : le singleton haut avant
    tout ». Defenseur : il garde ses petites cartes (pour passer sous le
    declarant) -> ecarte sa plus haute."""
    if v.seat in v.declarer_side:
        return best_misere_discard(v.hand)
    return _highest(v.legal)


def _misere_unload_key(v, c):
    """Defausse en misere : « on lache d'abord les cartes hautes des
    couleurs courtes » -- une haute carte protegee par des petites de sa
    couleur est moins urgente."""
    same = [r for r in _ranks(v.hand, suit_of(c)) if r < rank_of(c)]
    return rank_of(c) - 2 * len(same)


def _misere_declarer(v):
    """Declarant de misere (0 pli) ou de piccolo (exactement 1 pli)."""
    need_trick = v.kind == "piccolo" and v.tricks_won[v.seat] == 0
    later = v.still_to_play()
    if not v.current_trick:
        if need_trick:
            # « prendre son pli le plus tot possible » : une maitresse que
            # les autres doivent fournir
            takers = [c for c in v.legal if v.is_master(c)
                      and all(v.may_hold(o, suit_of(c)) for o in range(NUM_PLAYERS) if o != v.seat)]
            if takers:
                return _lowest(takers)
        # entame la plus sure : le plus de cartes non vues AU-DESSUS (quelqu'un
        # devra passer par-dessus), jamais une couleur ou personne ne fournit
        def risk(c):
            s = suit_of(c)
            above = sum(1 for u in v.unseen_in(s) if rank_of(u) > rank_of(c))
            nobody = not any(v.may_hold(o, s) for o in range(NUM_PLAYERS) if o != v.seat)
            bare = False
            if MIS_DECL_LEAD_GUARD:  # H3 : doubleton, on entame la petite -> la haute reste seche et prenable
                mine = [x for x in v.hand if suit_of(x) == s]
                if len(mine) == 2 and rank_of(c) < max(rank_of(x) for x in mine):
                    top = max(rank_of(x) for x in mine)
                    bare = any(rank_of(u) < top for u in v.unseen_in(s))
            return (nobody, bare, -above, rank_of(c))
        return min(v.legal, key=risk)
    led = suit_of(v.current_trick[0][1])
    winner_seat = trick_winner(v.current_trick, None)
    win_card = dict(v.current_trick)[winner_seat]
    following = [c for c in v.legal if suit_of(c) == led]
    if following:
        over = [c for c in following if rank_of(c) > rank_of(win_card)]
        if need_trick and over:
            sure = [c for c in over if not later or v.is_master(c)]
            if sure:
                return _highest(sure)  # prendre avec la plus haute : c'est elle qui genera ensuite
        under = [c for c in following if rank_of(c) < rank_of(win_card)]
        if under:
            return _highest(under)  # passer juste sous le pli
        # force de depasser : dernier a jouer -> prendre avec la plus haute
        # (se debarrasser d'une carte dangereuse) ; sinon la plus petite
        return _highest(following) if not later else _lowest(following)
    options = v.legal
    if need_trick:  # garder sa carte prenante
        keep = [c for c in v.legal if not v.is_master(c)]
        options = keep or v.legal
    return max(options, key=lambda c: _misere_unload_key(v, c))


def _misere_defense(v):
    """Defense contre une misere : faire prendre des plis aux declarants.
    Piccolo : tant que le declarant n'a pas son pli, l'en empecher (le
    depasser) ; ensuite, comme une misere, lui en faire prendre un 2e.
    Misere etalee : sa main est visible -> attaquer la couleur ou sa plus
    petite carte est la plus haute (Ecole : « la moindre faiblesse sera
    exploitee »)."""
    declarers = [d for d in v.declarer_side]
    block = {d for d in declarers if v.kind == "piccolo" and v.tricks_won[d] == 0}
    if not v.current_trick:
        if block:
            masters = [c for c in v.legal if v.is_master(c)]
            if masters:
                return _highest(masters)
        best = None
        for c in v.legal:
            s = suit_of(c)
            for d in declarers:
                if d in block or not v.may_hold(d, s):
                    continue
                shown = d if d in v.revealed else (d, s)
                if shown in v.revealed:
                    theirs = [x for x in v.revealed[shown] if suit_of(x) == s]
                    if not theirs or rank_of(c) > min(rank_of(x) for x in theirs):
                        continue
                    score = (min(rank_of(x) for x in theirs), -rank_of(c))
                else:
                    score = (0, -rank_of(c))
                if best is None or score > best[0]:
                    best = (score, c)
        if best is not None:
            return best[1]
        options = [c for c in v.legal if any(v.may_hold(d, suit_of(c)) for d in declarers)]
        return _lowest(options or v.legal)
    led = suit_of(v.current_trick[0][1])
    winner_seat = trick_winner(v.current_trick, None)
    win_card = dict(v.current_trick)[winner_seat]
    following = [c for c in v.legal if suit_of(c) == led]
    if following:
        if winner_seat in block:
            over = [c for c in following if rank_of(c) > rank_of(win_card)]
            if over:
                return _lowest(over)
        later_decl = [d for d in v.still_to_play() if d in v.declarer_side]
        if winner_seat in v.declarer_side:
            under = [c for c in following if rank_of(c) < rank_of(win_card)]
            if under:
                return _highest(under)
            return _highest(following) if MIS_DEF_FORCED_HIGH and not later_decl else _lowest(following)
        if MIS_DEF_MATE_HIGH and not later_decl and not block:
            return _highest(following)
        return _lowest(following)
    return _highest(v.legal)  # defausse : se debarrasser des hautes cartes


def _trick_state(v):
    led = suit_of(v.current_trick[0][1])
    winner_seat = trick_winner(v.current_trick, v.trump)
    win_card = dict(v.current_trick)[winner_seat]
    return led, winner_seat, win_card


def _wins_now(v, card):
    return trick_winner(v.current_trick + [(v.seat, card)], v.trump) == v.seat


def _safe_win(v, card, later):
    """`card` gagnerait le pli meme apres les adversaires restants (compte)."""
    led = suit_of(v.current_trick[0][1]) if v.current_trick else suit_of(card)
    opps = [s for s in later if s not in v.teammates(v.seat)]
    for s in opps:
        if suit_of(card) == v.trump:
            if led != v.trump and v.may_hold(s, led):
                continue  # doit fournir
            higher = [c for c in v.unseen_in(v.trump) if rank_of(c) > rank_of(card)]
            if higher and v.may_hold(s, v.trump):
                return False
        else:
            if v.may_hold(s, led):
                if not v.is_master(card):
                    return False
            elif v.may_ruff(s, led):
                return False
    return True


def _discard(v):
    """Defausse : jamais un atout si possible, jamais une carte maitresse ;
    la plus petite carte de la couleur la plus LONGUE (garder ses gardes ;
    DISCARD_LONG, 09/11 ; avant : la plus COURTE, se mettre en renom)."""
    side = [c for c in v.legal if suit_of(c) != v.trump] or v.legal
    non_master = [c for c in side if not v.is_master(c)] or side
    count = {s: sum(1 for c in v.hand if suit_of(c) == s) for s in range(NUM_SUITS)}
    if DISCARD_WEAK:
        mine = {s: sorted((rank_of(c) for c in v.hand if suit_of(c) == s), reverse=True) for s in range(NUM_SUITS)}
        if DISCARD_WEAK == "top":  # couleur dont la plus haute carte est la plus basse
            hon = {s: (r[0] if r else -1) for s, r in mine.items()}
        elif DISCARD_WEAK == "guard":  # honneurs GARDES (R second, D troisieme, V quatrieme ; As toujours)
            hon = {s: sum(1 for x in r if x >= JACK and len(r) > ACE - x) for s, r in mine.items()}
        else:  # True / "q" : honneurs V+ / D+
            low = QUEEN if DISCARD_WEAK == "q" else JACK
            hon = {s: sum(1 for x in r if x >= low) for s, r in mine.items()}
        if DISCARD_KEEP_MATE:  # garder la couleur annoncee par un coequipier
            for s in range(NUM_SUITS):
                if any(v.proposed_long(m, s) for m in v.teammates(v.seat)):
                    hon[s] += 2 if DISCARD_WEAK != "top" else 13
        return min(non_master, key=lambda c: (hon[suit_of(c)], -count[suit_of(c)], rank_of(c)))
    side_ok = DISCARD_SIDE is None or (DISCARD_SIDE == "def") == (v.seat not in v.declarer_side)
    if DISCARD_SHORT_WHEN_MATE and v.current_trick and trick_winner(v.current_trick, v.trump) in v.teammates(v.seat):
        side_ok = False
    if (DECL_DISCARD_MATE and v.current_trick and v.seat in v.declarer_side and v.contract.get("type") == "emballage"
            and (DECL_DISCARD_MATE == "all" or len(v.current_trick) == 3)
            and trick_winner(v.current_trick, v.trump) in v.teammates(v.seat)):
        side_ok = False
    if DISCARD_RUFFED_SHORT and v.current_trick and v.trump is not None:
        led, w_seat, w_card = _trick_state(v)
        if w_seat not in v.teammates(v.seat) and suit_of(w_card) == v.trump and led != v.trump:
            return min(non_master, key=lambda c: (count[suit_of(c)], rank_of(c)))
    if DISCARD_LONG and side_ok:
        if DISCARD_LONG_TOP:
            top = {s: max((rank_of(c) for c in v.hand if suit_of(c) == s), default=-1) for s in range(NUM_SUITS)}
            return min(non_master, key=lambda c: (-count[suit_of(c)], top[suit_of(c)], rank_of(c)))
        return min(non_master, key=lambda c: (-count[suit_of(c)], rank_of(c)))
    return min(non_master, key=lambda c: (count[suit_of(c)], rank_of(c)))


def _short_discard(v):
    """DECL_DISCARD4 : carte non maitresse de la couleur annexe la plus courte ; None = regle ordinaire."""
    cards = [c for c in v.legal if suit_of(c) != v.trump and not v.is_master(c)]
    if not cards:
        return None
    count = {s: sum(1 for c in v.hand if suit_of(c) == s) for s in range(NUM_SUITS)}
    n = min(count[suit_of(c)] for c in cards)
    if DECL_DISCARD4 == "single" and n > 1:
        return None
    sign = -1 if DECL_DISCARD4 == "high" else 1
    return min(cards, key=lambda c: (count[suit_of(c)], sign * rank_of(c)))


def _follow(v):
    led, winner_seat, win_card = _trick_state(v)
    later = v.still_to_play()
    mates = v.teammates(v.seat)
    partner_winning = winner_seat in mates
    following = [c for c in v.legal if suit_of(c) == led]

    if partner_winning:
        # ne jamais surcouper ni depasser le partenaire ; le laisser tenir la main
        partner_safe = not any(s not in mates for s in later) or _partner_safe(v, win_card, led, later)
        if RUFF_IF_OPP_LATER and v.trump is not None and not following and suit_of(win_card) != v.trump and any(
                s not in mates and not v.void[s][v.trump] and v.unseen_in(v.trump) for s in later):
            partner_safe = False
        if following:
            pos = len(v.current_trick) + 1
            declaring = v.seat in v.declarer_side
            if (DECL_2ND_TAKE_SAFE and declaring and pos == 2 and not partner_safe
                    and all(_wins_now(v, c) for c in following)):
                safe = [c for c in following if _safe_win(v, c, later)]
                return _lowest(safe) if safe else _highest(following)
            if FOLLOW_TRACE is not None:
                k = (v.contract["type"], "decl" if declaring else "def", pos, "sur" if partner_safe else "pas_sur",
                     "maitre_sure" if any(_wins_now(v, c) and _safe_win(v, c, later) for c in following) else "-",
                     "gagne" if any(_wins_now(v, c) for c in following) else "-", min(len(following), 3))
                FOLLOW_TRACE[k] = FOLLOW_TRACE.get(k, 0) + 1
            decl_high = DECL_OVERTAKE_HIGH if declaring and v.team_contract else None
            if decl_high in ("safe2", "both") and pos == 2 and partner_safe and any(s not in mates for s in later):
                return _highest(following)
            if (UNBLOCK_2ND and pos == 2 and partner_safe and len(following) <= 2
                    and (UNBLOCK_2ND == "all" or declaring)):
                tops = [c for c in following if v.is_master(c)]
                if tops:
                    return _highest(tops)
            no_pos = pos in NO_OVERTAKE_POS and not (NO_OVERTAKE_POS_SIDE == "def" and declaring)
            if not partner_safe and not NO_OVERTAKE and not no_pos:
                masters = [c for c in following if _wins_now(v, c) and _safe_win(v, c, later)]
                if masters:
                    return _highest(masters) if decl_high in ("masters", "both") else _lowest(masters)
            if UNBLOCK_LAST and not later:
                loose = [c for c in following if not v.is_master(c)]
                if loose:
                    return _highest(loose)
            if UNBLOCK_2ND_LOOSE and pos == 2 and len(following) <= 3 and suit_of(win_card) == led:
                loose = [c for c in following if not v.is_master(c) and rank_of(c) < rank_of(win_card)]
                if loose:
                    return _highest(loose)
            if (COVER_WEAK_PARTNER and not partner_safe and suit_of(win_card) == led
                    and any(s not in mates for s in later)
                    and (COVER_WEAK_PARTNER != "beat_low" or rank_of(win_card) <= 8)):
                cover = following if COVER_WEAK_PARTNER == "high" else [
                    c for c in following if rank_of(c) > rank_of(win_card)]
                if cover:
                    return _highest(cover)
            return _lowest(following)
        # renom dans la couleur du partenaire qui n'est PAS sur de tenir le pli :
        # couper (signalement 2026-10-23 : « ne joue pas d'atout en renom »)
        ruffs = [] if partner_safe or (NO_RUFF_PARTNER_2ND and len(v.current_trick) == 1) else [
            c for c in v.legal if suit_of(c) == v.trump and _wins_now(v, c)]
        if ruffs:
            safe = [c for c in ruffs if _safe_win(v, c, later)]
            return _lowest(safe) if safe else _lowest(ruffs)
        if (DECL_DISCARD4 and len(v.current_trick) == 3 and v.seat in v.declarer_side
                and v.contract.get("type") == "emballage" and v.trump is not None and led != v.trump
                and any(suit_of(c) == v.trump and _wins_now(v, c) for c in v.legal)):
            short = _short_discard(v)
            if short is not None:
                return short
        return _discard(v)

    winners = [c for c in v.legal if _wins_now(v, c)]
    if following:
        win_follow = [c for c in winners if suit_of(c) == led]
        if not win_follow:
            return _lowest(following)
        if not later or all(s in mates for s in later):
            return _lowest(win_follow)
        if ((SECOND_HAND_LOW or (SECOND_HAND_LOW_DEF and v.seat not in v.declarer_side
                                 and (SECOND_HAND_LOW_DEF != "team" or v.team_contract)))
                and len(v.current_trick) == 1 and any(s in mates for s in later)):
            return _lowest(following)
        safe = [c for c in win_follow if _safe_win(v, c, later)]
        f2 = (DEF_FOLLOW2 and len(v.current_trick) == 1 and v.seat not in v.declarer_side
              and v.contract.get("type") == "emballage")
        if safe:
            if (f2 and DEF_FOLLOW2 in ("keep", "both") and len(following) >= 2 and v.is_master(_lowest(safe))
                    and not v.is_master(_lowest(following))):
                return _lowest(following)  # garder la maitresse (dump def_follow2 : PIMC joue la plus petite)
            return _lowest(safe)
        if len(v.current_trick) == 1:
            if f2 and DEF_FOLLOW2 in ("top", "both"):
                return _highest(win_follow)  # pas de gagnante sure : prendre avec la plus haute (PIMC)
            return _lowest(following)  # second : petit
        return _lowest(win_follow) if THIRD_HAND_CHEAP else _highest(win_follow)  # troisieme : fort, forcer l'adversaire
    # renom dans la couleur demandee
    ruffs = [c for c in winners if suit_of(c) == v.trump]
    if ruffs:
        # le partenaire joue apres moi et prendra surement : ne pas couper
        mates_later = [s for s in later if s in mates]
        if mates_later and _mate_likely_wins(v, led, mates_later, later):
            return _discard(v)
        if DUCK_RUFF_SECOND and mates_later and len(v.current_trick) == 1:
            return _discard(v)
        if (DEF_DUCK_RUFF2 and mates_later and len(v.current_trick) == 1 and v.seat not in v.declarer_side
                and v.contract.get("type") in ("trou", "solo") and _duck_ruff2(v)):
            return _discard(v)
        safe = [c for c in ruffs if _safe_win(v, c, later)]
        return _lowest(safe) if safe else (_highest(ruffs) if RUFF_HIGH_IF_UNSAFE else _lowest(ruffs))
    return _discard(v)


def _duck_ruff2(v):
    _led, _w_seat, w_card = _trick_state(v)
    if suit_of(w_card) == v.trump:
        return False
    honor, master = rank_of(w_card) >= QUEEN, v.is_master(w_card)
    if DEF_DUCK_RUFF2 == "low":
        return not honor and not master
    if DEF_DUCK_RUFF2 == "nonHM":
        return not (honor and master)
    return True


def _partner_safe(v, win_card, led, later):
    for s in later:
        if s in v.teammates(v.seat):
            continue
        if suit_of(win_card) == v.trump:
            if v.may_hold(s, v.trump) and (led == v.trump or not v.may_hold(s, led)):
                higher = [c for c in v.unseen_in(v.trump) if rank_of(c) > rank_of(win_card)]
                if higher:
                    return False
        else:
            if v.may_hold(s, led):
                higher = [c for c in v.unseen_in(led) if rank_of(c) > rank_of(win_card)]
                if higher and not (PARTNER_SAFE_LAX and rank_of(win_card) >= QUEEN and len(higher) <= 1):
                    return False
            elif v.may_ruff(s, led):
                return False
    return True


def _mate_likely_wins(v, led, mates_later, later):
    """Le partenaire joue apres moi et est en renom (couperait) alors que
    l'adversaire suivant n'a plus d'atout, ou il tient la couleur."""
    for m in mates_later:
        if v.may_ruff(m, led):
            opps_after = [s for s in later if s not in v.teammates(v.seat) and later.index(s) > later.index(m)]
            if not any(v.may_ruff(s, led) for s in opps_after):
                return True
    return False


LEAD_BRANCH = None  # derniere branche d entame (diagnostic pimc_vs_expert --branch-key ; aucun effet sur le jeu)


def _tag(v, branch, card, info=""):
    global LEAD_BRANCH
    LEAD_BRANCH = branch + ("_M" if v.is_master(card) else "") + info
    return card


def _lead(v):
    global LEAD_BRANCH
    LEAD_BRANCH = "decl"
    mates = v.teammates(v.seat)
    opps = v.opponents()
    trump = v.trump
    my_trumps = [c for c in v.legal if suit_of(c) == trump]
    declaring = v.seat in v.declarer_side
    # defenseur SANS atout, contrat d equipe, pli 6+ (situation emb_def_lead0, conseil 17/11 soir)
    late0 = not declaring and trump is not None and not my_trumps and v.team_contract and len(v.hand) <= 8
    if DEF_TROU_TRUMP_LEAD and not declaring and my_trumps and v.contract.get("type") == "trou":
        late = len(v.hand) <= (8 if DEF_TROU_TRUMP_LEAD.startswith("p6") else 12)
        top = _highest(my_trumps)
        if late and len(my_trumps) <= (3 if DEF_TROU_TRUMP_LEAD.endswith("123") else 2) and v.is_master(top):
            return _tag(v, "trou_atM", top)

    # 1. declarant : tirer les atouts adverses
    if declaring and my_trumps:
        outstanding = (len(v.unseen_in(trump)) if DRAW_COUNT_RAW and v.team_contract
                       else v.opponent_trumps_outstanding())
        opps_with_trumps = [s for s in opps if not v.void[s][trump]]
        if v.team_contract:
            # tirer tant qu'UN adversaire peut encore couper (signalement 2026-10-23 :
            # « laisse les adversaires utiliser leurs atouts en renom »)
            keep_drawing = outstanding > DRAW_STOP_OUTSTANDING and len(opps_with_trumps) >= 1
            # Ecole : « garder un atout de controle pour couper la longue
            # adverse » -- ne pas purger avec son dernier atout
            if len(my_trumps) == 1 and len(my_trumps) < len(v.legal) and not DRAW_WITH_LAST_TRUMP:
                keep_drawing = False
        else:  # solo : 3 adversaires, tirer tant que 2+ peuvent encore en avoir
            keep_drawing = outstanding > 0 and len(opps_with_trumps) >= (1 if SOLO_DRAW_ALL else 2)
        masters = [c for c in my_trumps if v.is_master(c)]
        if (keep_drawing and v.team_contract and len(my_trumps) < DRAW_MIN_TRUMPS and len(my_trumps) < len(v.legal)
                and not (DRAW_MIN_MASTER_OK and masters)):
            keep_drawing = False
        if keep_drawing and DRAW_NEED_MASTER and v.team_contract and not masters:
            keep_drawing = False
        if keep_drawing:
            if masters:
                return _highest(masters)
            if CASH_BEFORE_DRAW and (CASH_BEFORE_DRAW != "team" or v.team_contract):
                side_masters = [c for c in v.legal if suit_of(c) != trump and v.is_master(c)
                                and not any(v.may_ruff(o, suit_of(c)) for o in opps)]
                if side_masters:
                    return _highest(side_masters)
            if TRUMP_LEAD_SEQUENCE:
                ranks = {rank_of(c): c for c in my_trumps}
                seq = [r for r in ranks if r >= JACK and r - 1 in ranks]
                if seq:
                    return ranks[max(seq)]
            return _lowest(my_trumps)

    # 2. jouer le renom du coequipier (il coupe), si l'adversaire apres lui ne surcoupe pas
    cash_first = (KEEP_TRUMPS_VS_VOID and trump is not None and all(v.void[o][trump] for o in opps)
                  and any(suit_of(c) != trump and v.is_master(c) for c in v.legal))
    for m in ([] if cash_first else mates):
        for s in range(NUM_SUITS):
            if s == trump or not v.may_ruff(m, s):
                continue
            cards = [c for c in v.legal if suit_of(c) == s]
            if not cards:
                continue
            order = [(v.seat + i) % NUM_PLAYERS for i in range(1, NUM_PLAYERS)]
            after_mate = order[order.index(m) + 1:]
            if not any(v.may_ruff(o, s) for o in after_mate if o in opps):
                if DEF0_RENOM == "skip" and late0:
                    continue
                before = any(o in opps for o in order[:order.index(m)])
                few_trumps = len(v.unseen_in(trump)) <= 2
                if DEF0_RENOM == "high_cond" and late0 and (before or few_trumps):
                    return _tag(v, "renom", _highest(cards), ("_av" if before else "") + ("_t2" if few_trumps else ""))
                if DEF0_RENOM == "high_t2low" and not declaring:  # a38 : plus haute, sauf <= 2 atouts non vus (coequipier peut-etre sans atout)
                    return _tag(v, "renom", _lowest(cards) if few_trumps else _highest(cards), "_t2" if few_trumps else "")
                if DEF0_RENOM == "high_all" and not declaring or DEF0_RENOM == "high" and late0:
                    return _tag(v, "renom", _highest(cards))
                if DEF0_RENOM == "master" and late0:
                    top = [c for c in cards if v.is_master(c)]
                    if top:
                        return _tag(v, "renom", _highest(top))
                return _tag(v, "renom", _lowest(cards), ("_av" if before else "") + ("_t2" if few_trumps else ""))

    # 3. encaisser une carte maitresse dans une couleur ou aucun adversaire ne coupe
    def ruff_risk(s):
        if trump is None or s == trump:
            return False
        if any(v.may_ruff(o, s) for o in opps):
            return True
        if RUFF_RISK_VOID_ONLY == "all" or (RUFF_RISK_VOID_ONLY == "def" and not declaring):
            return False
        # compte par l'enchere/les longueurs : peu de cartes restantes chez
        # les adversaires dans cette couleur -> risque de coupe
        remaining = len(v.unseen_in(s))
        for m in mates:
            if v.proposed_long(m, s):
                remaining -= 3
        return remaining < len(opps) and any(v.may_hold(o, trump) for o in opps)

    masters = [c for c in v.legal if suit_of(c) != trump and v.is_master(c) and not ruff_risk(suit_of(c))]
    if (DEF_NT_KEEP_MASTERS and not declaring and trump is not None and not my_trumps
            and (DEF_NT_KEEP_MASTERS == "all" or len(v.hand) <= 8)
            and (DEF_NT_KEEP_MASTERS != "late_team" or v.team_contract)):
        masters = []
    if DEF0_CASH_MARGIN is not None and late0:
        masters = [c for c in masters if len(v.unseen_in(suit_of(c))) >= len(opps) + DEF0_CASH_MARGIN]
    if masters:
        return _tag(v, "maitresse", _highest(masters))

    # 4. se mettre en renom : singleton d'une couleur annexe si on a de
    #    l'atout -- mais jamais un PETIT singleton (Ecole du whist : « faux
    #    renom, ton partenaire va y gaspiller ses honneurs » ; « seul un
    #    honneur sec est tolere »)
    side = [c for c in v.legal if suit_of(c) != trump]
    count = {s: sum(1 for c in v.hand if suit_of(c) == s) for s in range(NUM_SUITS)}
    if my_trumps and not declaring:
        singletons = [c for c in side if count[suit_of(c)] == 1 and not v.is_master(c)
                      and rank_of(c) >= JACK and not ruff_risk(suit_of(c))]
        if singletons:
            return singletons[0]
        if DEF_LEAD_SHORT:
            short = [c for c in side if count[suit_of(c)] <= 2 and not v.is_master(c) and not ruff_risk(suit_of(c))]
            if short:
                return min(short, key=lambda c: (count[suit_of(c)], -rank_of(c)))

    # 5. defaut : petite carte de la plus longue couleur annexe ; jamais dans
    #    la couleur annoncee par un adversaire (il y est long). Declarant :
    #    sans coupe adverse. Defense (Ecole) : « jouer la couleur longue de la
    #    defense pour forcer l'annonceur a couper » -- chaque coupe lui mange
    #    un atout ; et jamais l'atout (« purger, c'est lui rendre service »).
    if LEAD_PARTNER_SUIT and not declaring:
        theirs = [c for c in side if any(v.proposed_long(m, suit_of(c)) for m in mates)]
        if theirs:
            if DEF0_PARTNER_LOW and late0:
                return _tag(v, "coeq", _lowest(theirs))
            if PARTNER_SUIT_TOP_SHORT:
                short = [c for c in theirs if count[suit_of(c)] == 2]
                if short:
                    return _tag(v, "coeq_court", _highest(short))
            if PARTNER_SUIT_HIGH:
                return _tag(v, "coeq", _seq_top(theirs, SIDE_LEAD_SEQUENCE) or _highest(theirs))
            return _tag(v, "coeq", _seq_top(theirs, SIDE_LEAD_SEQUENCE) or _lowest(theirs))
    safe_side = side if not declaring else ([c for c in side if not ruff_risk(suit_of(c))] or side)
    if safe_side:
        not_theirs = [c for c in safe_side if not any(v.proposed_long(o, suit_of(c)) for o in opps)] or safe_side
        if DEF_LEAD_SEQ_ANY and not declaring:
            top = _seq_top(not_theirs, True)
            if top is not None:
                return _tag(v, "longue", top)
        if DEF_LEAD_PASSIVE and not declaring:
            bare = [c for c in not_theirs if not any(suit_of(x) == suit_of(c) and rank_of(x) >= JACK for x in v.hand)]
            not_theirs = bare or not_theirs
        longest = max(count[suit_of(c)] for c in not_theirs)
        pick = [c for c in not_theirs if count[suit_of(c)] == longest]
        if DEF0_LONG_LOW and late0:
            return _tag(v, "longue", _lowest(pick))
        if DECL_LEAD_STRONG and declaring:
            hon = {s: sum(1 for c in v.hand if suit_of(c) == s and rank_of(c) >= JACK) for s in range(NUM_SUITS)}
            best = max((hon[suit_of(c)], count[suit_of(c)]) for c in not_theirs)
            pick = [c for c in not_theirs if (hon[suit_of(c)], count[suit_of(c)]) == best]
        return _tag(v, "longue", (SIDE_LEAD_SEQUENCE and _seq_top(pick, True)) or _lowest(pick))
    if LAST_LEAD_MASTER:
        masters = [c for c in v.legal if v.is_master(c)]
        if masters:
            return _tag(v, "fin_maitresse", _highest(masters))
    return _tag(v, "fin", _lowest(v.legal))


def _seq_top(cards, on):
    """Tete de sequence d'honneurs (>= 10 suivi de la carte juste en dessous),
    ou None."""
    if not on:
        return None
    by = {(suit_of(c), rank_of(c)): c for c in cards}
    tops = [c for c in cards if rank_of(c) >= JACK - 1 and (suit_of(c), rank_of(c) - 1) in by]
    return max(tops, key=rank_of) if tops else None
