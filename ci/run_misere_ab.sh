#!/usr/bin/env bash
set -euo pipefail
# part=moine_replay : rejeu de deux donnes de Grande Misere (scripts/moine_replay.py), pas d'A/B.
if [ "${AB_PART:-}" = moine_replay ]; then
  python -u scripts/moine_replay.py
  exit 0
fi
# part=trou_<graine> : annonces au-dessus du Trou (scripts/trou_overbid_ab.py), apres les tests du moteur.
if [[ "${AB_PART:-}" == trou_* ]]; then
  python -u scripts/test_engine.py & t1=$!
  python -u scripts/test_expert_bot.py & t2=$!
  wait "$t1"; wait "$t2"
  python -u scripts/trou_overbid_ab.py --minutes "${FREE_MINUTES:-30}" --workers 4 --weights godot_weights_ingame --seed "${AB_PART#trou_}"
  exit 0
fi
# part=relance_<graine> : relances au-dessus du contrat en tete (scripts/raise_on_top_ab.py).
if [[ "${AB_PART:-}" == relance_* ]]; then
  python -u scripts/raise_on_top_ab.py --minutes "${FREE_MINUTES:-30}" --workers 4 --weights godot_weights_ingame --seed "${AB_PART#relance_}"
  exit 0
fi
# part=bluff_<graine> : bluff du joueur contre l'emballeur qui remonte a 9 (scripts/bluff_ab.py).
if [[ "${AB_PART:-}" == bluff_* ]]; then
  python -u scripts/bluff_ab.py --minutes "${FREE_MINUTES:-30}" --workers 4 --weights godot_weights_ingame --seed "${AB_PART#bluff_}"
  exit 0
fi
# part=bluffia_<etat> : bluffeur force contre l'IA libre (scripts/bluff_vs_ai.py) ; etat = free_bid-<etat>.pt.enc. Mesure seule.
if [[ "${AB_PART:-}" == bluffia_* ]]; then
  F="free_bid-${AB_PART#bluffia_}.pt.enc"
  gh release download checkpoint-latest -p "$F" -D .
  openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:STATE_KEY -in "$F" -out free_bid.pt
  python -u scripts/bluff_vs_ai.py --state free_bid.pt --minutes "${FREE_MINUTES:-15}" --workers 4 --weights godot_weights_ingame
  exit 0
fi
# part=table_<variantes|humain>_<graine> : IA libre de 11 h, variantes ou table avec un humain simule (scripts/free_bid_table.py). Mesure
# seule ; FREE_MINUTES = donnes (100000 par defaut).
if [[ "${AB_PART:-}" == table_* ]]; then
  IFS=_ read -r _ TMODE TSEED <<< "$AB_PART"
  F=free_bid-chaude_aveugle_0.01_0_1.pt.enc
  gh release download checkpoint-latest -p "$F" -D .
  openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:STATE_KEY -in "$F" -out free_bid.pt
  python -u scripts/test_free_bid_table.py
  python -u scripts/free_bid_table.py --state free_bid.pt --mode "$TMODE" --deals "${FREE_MINUTES:-100000}" --workers 4 --weights godot_weights_ingame --seed "$TSEED" \
    --raw "table_humain_$TSEED.csv.gz"
  if [ "$TMODE" = humain ]; then gh release upload checkpoint-latest "table_humain_$TSEED.csv.gz" --clobber; fi
  exit 0
fi
# Reseau de depart d'un tour : 1 = IA de 11 h ; 0 (essai de la chaine, notes du tour 7) = copie du tour 6 ; 2 = copie du pilote ; 5 = gagnante de tour4b ; ensuite = copie du tour precedent.
tour_base() { case "$1" in 1) echo chaude_aveugle_0.01_0_1 ;; 2) echo pilote_1 ;; 5) echo depart_5 ;; 0) echo tour_8 ;; 8) echo tour_6 ;; *) echo "tour_$(($1 - 1))" ;; esac; }
# tour 9 et plus : carte du jeu avec le correcteur v2 (docs/mesures/tour9-20270102.md) ; ci/expert_defence = contrats defendus par ExpertBot
fetch_cards() {
  CARDS=(); if [ "$1" != 0 ] && [ "$1" -lt 9 ]; then return 0; fi  # 0 : essai de la chaine du tour 9
  gh release download checkpoint-latest -p correcteur_v2.pt -D . --clobber
  CARDS=(--corrector correcteur_v2.pt --expert-defence $(cat ci/expert_defence))
}
fetch_state() {
  gh release download checkpoint-latest -p "free_bid-$1.pt.enc" -D . --clobber
  openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:STATE_KEY -in "free_bid-$1.pt.enc" -out "$2"
}
# part=humainpilote_<graine>[_<copie>] : table avec l'humain simule, une copie (pilote_1 par defaut) a la place de l'IA de 11 h. Mesure seule.
if [[ "${AB_PART:-}" == humainpilote_* ]]; then
  IFS=_ read -r _ TSEED COPIE <<< "$AB_PART"
  fetch_state chaude_aveugle_0.01_0_1 base.pt
  fetch_state "${COPIE:-pilote_1}" copie.pt
  python -c "import torch; a = torch.load('base.pt', map_location='cpu'); a['net'] = torch.load('copie.pt', map_location='cpu')['net']; torch.save(a, 'free_bid.pt')"
  python -u scripts/test_free_bid_table.py
  python -u scripts/free_bid_table.py --state free_bid.pt --mode humain --deals "${FREE_MINUTES:-100000}" --workers 4 --weights godot_weights_ingame --seed "$TSEED" \
    --raw "table_$AB_PART.csv.gz"
  gh release upload checkpoint-latest "table_$AB_PART.csv.gz" --clobber
  exit 0
fi
# part=partenaire_<graine> : pourquoi l'IA du tour 3 rate ses emballages avec l'humain simule (scripts/human_partner.py). Mesure seule ;
# FREE_MINUTES = donnes. part=partenairedetail_<graine> : entree ou montee (--detail).
# part=partenairelibre_<graine>[_<quart 0..3>] : l'humain simule monte selon l'IA libre (--libre) ; quart = FREE_MINUTES donnes a la suite.
if [[ "${AB_PART:-}" == partenaire_* || "${AB_PART:-}" == partenairedetail_* || "${AB_PART:-}" == partenairelibre_* ]]; then
  DETAIL=(); if [[ "$AB_PART" == partenairedetail_* ]]; then DETAIL=(--detail); elif [[ "$AB_PART" == partenairelibre_* ]]; then DETAIL=(--libre); fi
  IFS=_ read -r _ PSEED PART4 <<< "$AB_PART"
  fetch_state tour_3 free_bid.pt
  python -u scripts/test_human_partner.py
  python -u scripts/human_partner.py --state free_bid.pt --deals "${FREE_MINUTES:-50000}" --workers 4 --weights godot_weights_ingame \
    --seed "$PSEED" --first $((${PART4:-0} * ${FREE_MINUTES:-50000})) --raw "$AB_PART.csv.gz" "${DETAIL[@]}"
  gh release upload checkpoint-latest "$AB_PART.csv.gz" --clobber
  exit 0
fi
# part=tableparole_<profil>_<n> et part=reponsede_<profil>_<n> (profil : 1027, 0927, bruite25) : table entiere (scripts/parole_table.py) et
# reponse du proposeur (scripts/parole_answer.py) avec un autre joueur simule. Mesures seules ; FREE_MINUTES = duree.
if [[ "${AB_PART:-}" == tableparole_* || "${AB_PART:-}" == reponsede_* ]]; then
  IFS=_ read -r PQUOI PROFIL PSEED <<< "$AB_PART"
  case "$PROFIL" in 1027|0927) PROFIL="joueur_$PROFIL" ;; esac
  case "$PROFIL" in joueur_1027) POFF=100 ;; joueur_0927) POFF=200 ;; *) POFF=300 ;; esac
  if [ "$PQUOI" = tableparole ]; then S=parole_table; else S=parole_answer; fi
  python -u "scripts/test_$S.py"
  python -u "scripts/$S.py" --minutes "${FREE_MINUTES:-25}" --seed "$((POFF + PSEED))" --human "$PROFIL" --workers 4 --weights godot_weights_ingame --raw "$AB_PART.json.gz"
  gh release upload checkpoint-latest "$AB_PART.json.gz" --clobber
  exit 0
fi
# part=version_<profil>_<n> : prochaine version du jeu contre l'actuelle (scripts/next_version.py). Mesure seule ; FREE_MINUTES = duree.
if [[ "${AB_PART:-}" == version_* ]]; then
  IFS=_ read -r _ PROFIL PSEED <<< "$AB_PART"
  case "$PROFIL" in 1027) POFF=100; PROFIL=joueur_1027 ;; 0927) POFF=200; PROFIL=joueur_0927 ;; bruite25) POFF=300 ;; bruite10) POFF=400 ;; *) POFF=500 ;; esac
  python -u scripts/test_parole_rule.py
  python -u scripts/test_next_version.py
  python -u scripts/next_version.py --minutes "${FREE_MINUTES:-25}" --seed "$((POFF + PSEED))" --human "$PROFIL" --workers 4 --weights godot_weights_ingame --raw "$AB_PART.json.gz"
  gh release upload checkpoint-latest "$AB_PART.json.gz" --clobber
  exit 0
fi
# part=reponse_<n> : reponse d'un proposeur a qui on passe la parole (scripts/parole_answer.py). Mesure seule ; FREE_MINUTES = duree.
if [[ "${AB_PART:-}" == reponse_* ]]; then
  python -u scripts/test_parole_answer.py
  python -u scripts/parole_answer.py --minutes "${FREE_MINUTES:-25}" --seed "${AB_PART#*_}" --workers 4 --weights godot_weights_ingame --raw "$AB_PART.json.gz"
  gh release upload checkpoint-latest "$AB_PART.json.gz" --clobber
  exit 0
fi
# part=parole_<n> : passer la parole au proposeur au lieu de se coucher (scripts/parole_ab.py). Mesure seule ; FREE_MINUTES = duree.
if [[ "${AB_PART:-}" == parole_* ]]; then
  python -u scripts/test_parole_ab.py
  python -u scripts/parole_ab.py --minutes "${FREE_MINUTES:-25}" --seed "${AB_PART#*_}" --workers 4 --weights godot_weights_ingame --raw "$AB_PART.json.gz"
  gh release upload checkpoint-latest "$AB_PART.json.gz" --clobber
  exit 0
fi
# part=legere_<n> : simuler 8 donnes avant d'annoncer, cartes de l'ExpertBot (scripts/light_search.py). Mesure seule ; FREE_MINUTES = duree.
if [[ "${AB_PART:-}" == legere_* ]]; then
  fetch_state tour_3 free_bid.pt
  python -u scripts/test_light_search.py
  python -u scripts/light_search.py --state free_bid.pt --minutes "${FREE_MINUTES:-25}" --part "${AB_PART#*_}" --workers 4 \
    --weights godot_weights_ingame --raw "$AB_PART.json.gz"
  gh release upload checkpoint-latest "$AB_PART.json.gz" --clobber
  exit 0
fi
# part=habitudes_<n> : gain au mieux d'une IA qui connait les habitudes d'annonce d'un joueur (scripts/habit_ceiling.py). Mesure seule ; FREE_MINUTES = duree.
if [[ "${AB_PART:-}" == habitudes_* ]]; then
  fetch_state tour_3 free_bid.pt
  python -u scripts/test_habit_ceiling.py
  python -u scripts/test_bid_margin.py
  python -u scripts/habit_ceiling.py --state free_bid.pt --minutes "${FREE_MINUTES:-120}" --part "${AB_PART#*_}" --workers 4 \
    --weights godot_weights_ingame --raw "$AB_PART.json.gz"
  gh release upload checkpoint-latest "$AB_PART.json.gz" --clobber
  exit 0
fi
# part=plafond_<n> : gain au mieux d'une IA qui connait le taux de bluff (scripts/bluff_ceiling.py). Mesure seule ; FREE_MINUTES = donnes.
if [[ "${AB_PART:-}" == plafond_* ]]; then
  fetch_state tour_3 free_bid.pt
  python -u scripts/test_bluff_ceiling.py
  python -u scripts/bluff_ceiling.py --state free_bid.pt --deals "${FREE_MINUTES:-12500}" --part "${AB_PART#*_}" --workers 4 \
    --weights godot_weights_ingame --raw "$AB_PART.json.gz"
  gh release upload checkpoint-latest "$AB_PART.json.gz" --clobber
  exit 0
fi
# part=duelcoriaces_<n> : tour 3 contre la graine 1 en place dans « Coriaces » (scripts/duel_free.py). Mesure seule ; FREE_MINUTES = donnes.
if [[ "${AB_PART:-}" == duelcoriaces_* ]]; then
  fetch_state chaude_aveugle_0.01_0_1 ancienne.pt
  fetch_state tour_3 nouvelle.pt
  python -u scripts/test_duel_free.py
  python -u scripts/duel_free.py --old ancienne.pt --new nouvelle.pt --deals "${FREE_MINUTES:-25000}" --part "${AB_PART#*_}" --workers 4 \
    --weights godot_weights_ingame --raw "$AB_PART.json.gz"
  gh release upload checkpoint-latest "$AB_PART.json.gz" --clobber
  exit 0
fi
# part=mutations_<k> : un bug volontaire a la fois, quels tests l'attrapent (scripts/mutation_check.py, 5 parts). Mesure seule.
if [[ "${AB_PART:-}" == mutations_* ]]; then
  python -u scripts/mutation_check.py --share "${AB_PART#*_}/5"
  exit 0
fi
# part=cartes_<n> : notes pour le correcteur du jeu de la carte (scripts/train_card.py). 1 a 49 : defense d'etalee ; 50 et plus : solo et
# emballage, declarants ; 63 et plus : solo seul. 900 et plus : essai, suivi d'un duel du correcteur v1 contre lui-meme (ecart 0 attendu).
# Lot v2 = LOT2 ; le dernier run fini lance part=apprend_v2, qui lance le jugement (docs/mesures/entrainement-correcteur-20270101.md, whist-ai).
LOT2=$(for n in $(seq 7 12) $(seq 63 74); do echo "cartes_$n.npz"; done)
if [[ "${AB_PART:-}" == cartes_* ]]; then
  fetch_state tour_8 tour_8.pt
  python -u scripts/test_train_card.py & t1=$!
  python -u scripts/test_card_blunders.py & t2=$!
  python -u scripts/test_card_fit.py & t3=$!
  wait "$t1"; wait "$t2"; wait "$t3"
  N="${AB_PART#*_}"
  if [ $((N % 100)) -lt 50 ]; then ONLY=misere_etalee:def; elif [ $((N % 100)) -lt 63 ]; then ONLY=solo:decl,emballage:decl; else ONLY=solo:decl; fi
  python -u scripts/train_card.py --make "$AB_PART.npz" --state tour_8.pt --only "$ONLY" --minutes "${FREE_MINUTES:-300}" --part "$N" --workers 4
  gh release upload checkpoint-latest "$AB_PART.npz" --clobber
  if [ "$N" -ge 900 ]; then
    python -u scripts/train_card.py --fit "$AB_PART.npz" --only "$ONLY" --out essai.pt
    gh release download checkpoint-latest -p correcteur_v1.pt -D .
    python -u scripts/train_card.py --duel correcteur_v1.pt --old correcteur_v1.pt --state tour_8.pt --minutes 3 --part "$N" --workers 4
  elif grep -qxF "$AB_PART.npz" <<< "$LOT2"; then
    HAVE=$(gh release view checkpoint-latest --json assets -q '.assets[]|select(.state=="uploaded")|.name')
    N2=$(grep -cxFf <(echo "$LOT2") <<< "$HAVE" || true)
    echo "lot v2 : $N2 sur $(wc -l <<< "$LOT2")"
    if [ "$N2" -eq "$(wc -l <<< "$LOT2")" ]; then gh workflow run train.yml -f mode=misere_ab -f part=apprend_v2; fi
  fi
  exit 0
fi
# part=qualite_<n> : 400 ou 1 200 mondes candidats (train_card.py --quality). 910 etalee, 960 solo et emballage. Mesure seule.
if [[ "${AB_PART:-}" == qualite_* ]]; then
  fetch_state tour_8 tour_8.pt
  N="${AB_PART#*_}"
  if [ $((N % 100)) -lt 50 ]; then ONLY=misere_etalee:def; else ONLY=solo:decl,emballage:decl; fi
  python -u scripts/train_card.py --quality --state tour_8.pt --only "$ONLY" --minutes "${FREE_MINUTES:-120}" --part "$N" --workers 4
  exit 0
fi
# part=apprend_<nom> : apprentissage sur les notes cartes_1 a cartes_99 -> correcteur_<nom>.pt (train_card.py --fit).
if [[ "${AB_PART:-}" == apprend_* ]]; then
  NOM="${AB_PART#*_}"
  ASSETS=$(gh release view checkpoint-latest --json assets -q '.assets[].name')
  if grep -qxF "correcteur_$NOM.pt" <<< "$ASSETS"; then echo "correcteur_$NOM.pt existe deja"; exit 0; fi  # deux runs de notes finis ensemble
  python -u scripts/test_card_fit.py
  gh release download checkpoint-latest -p 'cartes_?.npz' -p 'cartes_??.npz' -D notes
  python -u scripts/train_card.py --fit notes/*.npz --only solo:decl,misere_etalee:def --out "correcteur_$NOM.pt"
  gh release upload checkpoint-latest "correcteur_$NOM.pt" --clobber
  if [ "$NOM" = v2 ]; then
    for p in bancfinal_v2_{25..28} bancfinal_v2_{56..61} corrduel_v2_{7..12}; do gh workflow run train.yml -f mode=misere_ab -f part="$p" -f minutes=180; done
  fi
  exit 0
fi
# part=bancfinal_<nom>_<n> (21 a 49 etalee, 50 a 99 solo et emballage) et part=corrduel_<nom>_<n> : ce correcteur est juge. Mesure seule.
if [[ "${AB_PART:-}" == bancfinal_* || "${AB_PART:-}" == corrduel_* ]]; then
  IFS=_ read -r KIND NOM N <<< "$AB_PART"
  fetch_state tour_8 tour_8.pt
  gh release download checkpoint-latest -p "correcteur_$NOM.pt" -D .
  if [ "$KIND" = corrduel ]; then
    # apres v1 (accepte pour la 1.3.17) : duel contre v1
    OLD=(); if [ "$NOM" != v1 ]; then gh release download checkpoint-latest -p correcteur_v1.pt -D .; OLD=(--old correcteur_v1.pt); fi
    python -u scripts/train_card.py --duel "correcteur_$NOM.pt" "${OLD[@]}" --state tour_8.pt --minutes "${FREE_MINUTES:-120}" --part "$N" --workers 4
    exit 0
  fi
  [ "$N" -ge 21 ] && [ "$N" -le 99 ]
  if [ "$N" -lt 50 ]; then ONLY=misere_etalee:def; elif [ "$NOM" = v1 ]; then ONLY=solo:decl,emballage:decl; else ONLY=solo:decl; fi
  python -u scripts/card_blunders.py --state tour_8.pt --corrector "correcteur_$NOM.pt" --only "$ONLY" --minutes "${FREE_MINUTES:-300}" --part "$N" --workers 4 --raw "$AB_PART.jsonl.gz"
  gh release upload checkpoint-latest "$AB_PART.jsonl.gz" --clobber
  exit 0
fi
# part=apres_<bids|bidsv1|grande|defence|suites>_<n> : ce que change le correcteur v2, ou v1 (scripts/after_corrector.py). 900 et plus : essai. Mesure seule.
if [[ "${AB_PART:-}" == apres_* ]]; then
  IFS=_ read -r _ WHAT N <<< "$AB_PART"
  V=v2; if [ "$WHAT" = bidsv1 ]; then V=v1; WHAT=bids; fi
  fetch_state tour_8 tour_8.pt
  gh release download checkpoint-latest -p "correcteur_$V.pt" -D .
  python -u scripts/test_after_corrector.py godot_weights_ingame "correcteur_$V.pt"
  python -u scripts/after_corrector.py "--$WHAT" --corrector "correcteur_$V.pt" --state tour_8.pt --minutes "${FREE_MINUTES:-120}" --part "$N" --workers 4 --raw "$AB_PART.json.gz"
  gh release upload checkpoint-latest "$AB_PART.json.gz" --clobber
  exit 0
fi
# part=fautes_<n> : banc de fautes grossieres du jeu de la carte, encheres du tour 3 en jeu (scripts/card_blunders.py). Mesure seule.
if [[ "${AB_PART:-}" == fautes_* ]]; then
  fetch_state tour_3 tour_3.pt
  python -u scripts/test_card_blunders.py
  # parties 1 a 10 : miseres ; 11 et plus : emballage et solo
  if [ "${AB_PART#*_}" -le 10 ]; then ONLY=(--only misere_ --target 600); else ONLY=(--only emballage,solo --target 1300); fi
  python -u scripts/card_blunders.py --state tour_3.pt "${ONLY[@]}" --minutes "${FREE_MINUTES:-300}" --part "${AB_PART#*_}" --workers 4 --raw "$AB_PART.jsonl.gz"
  gh release upload checkpoint-latest "$AB_PART.jsonl.gz" --clobber
  exit 0
fi
# part=dueltour<6|8>_<n> : ce tour contre le tour 3 en place dans « Coriaces », bots actuels du jeu (scripts/duel_free.py). Mesure seule.
if [[ "${AB_PART:-}" == dueltour[68]_* ]]; then
  fetch_state tour_3 ancienne.pt
  DUEL="${AB_PART%%_*}"; fetch_state "tour_${DUEL#dueltour}" nouvelle.pt
  python -u scripts/test_duel_free.py
  python -u scripts/duel_free.py --old ancienne.pt --new nouvelle.pt --deals "${FREE_MINUTES:-25000}" --part "${AB_PART#*_}" --workers 4 \
    --weights godot_weights_ingame --current-bots --raw "$AB_PART.json.gz"
  gh release upload checkpoint-latest "$AB_PART.json.gz" --clobber
  exit 0
fi
# part=notes_<tour>_<bots|IA>_<graine> : notes simulees des decisions du reseau de depart de ce tour. FREE_MINUTES = duree.
if [[ "${AB_PART:-}" == notes_* ]]; then
  IFS=_ read -r _ TOUR TTABLE TSEED <<< "$AB_PART"
  BOTS=(); if [ "$TOUR" = 0 ] || [ "$TOUR" -ge 8 ]; then BOTS=(--current-bots); fi
  fetch_state "$(tour_base "$TOUR")" free_bid.pt
  fetch_cards "$TOUR"
  python -u scripts/test_bid_margin.py "${BOTS[@]}"
  RAW="marge_${TTABLE}_$TSEED.jsonl.gz"
  python -u scripts/bid_margin.py --state free_bid.pt --table "$TTABLE" --deals 60000 --minutes "$FREE_MINUTES" --workers 4 \
    --weights godot_weights_ingame --seed "$TSEED" --raw "$RAW" "${BOTS[@]}" "${CARDS[@]}"
  gh release upload checkpoint-latest "$RAW" --clobber
  exit 0
fi
# Un tour = 18 runs de notes (10 contre les bots, 8 contre les IA) + tour_<n>.
names() { for g in $(seq 1 10); do echo "marge_bots_$(($1 * 10 - 10 + g)).jsonl.gz"; done; for g in $(seq 1 8); do echo "marge_IA_$(($1 * 10 - 10 + g)).jsonl.gz"; done; }
start_tour() {
  # reste apres les notes : mise en place 10, apprentissage et match 190, humain simule 45, marge 15
  left=$(( ( $(date -u -d "$(cat ci/tours_stop_at)" +%s) - $(date -u +%s) ) / 60 - 260 ))
  if [ "$left" -lt 40 ]; then echo "pas de tour suivant (reste $left min)"; return 0; fi
  [ "$left" -gt 240 ] && left=240
  for f in $(names "$1"); do
    IFS=_ read -r _ t g <<< "${f%.jsonl.gz}"
    gh workflow run train.yml -f mode=misere_ab -f part="notes_${1}_${t}_$g" -f minutes="$left"
  done
  gh workflow run train.yml -f mode=misere_ab -f part="tour_$1" -f minutes="$left"
}
# part=tour4b : les notes du tour 4 reapprises avec des reglages plus pousses, jugees contre la copie du tour 4. La gagnante lance le tour 5.
if [[ "${AB_PART:-}" == tour4b ]]; then
  fetch_state tour_3 free_bid.pt
  fetch_state tour_4 tour_4.pt
  python -u scripts/test_search_pilot.py
  mkdir -p notes
  for g in 31 32 33 34 35 36 37 38; do gh release download checkpoint-latest -p "marge_bots_$g.jsonl.gz" -D notes; done
  for g in 31 32 33 34 35 36; do gh release download checkpoint-latest -p "marge_IA_$g.jsonl.gz" -D notes; done
  python -u scripts/search_pilot.py --tour 4 --state free_bid.pt --versus tour_4.pt --goal 0.02 --raw notes/*.jsonl.gz --out copie.pt \
    --minutes "${FREE_MINUTES:-180}" --workers 4 --weights godot_weights_ingame | tee verdict.txt
  grep -q "^SEARCH_PILOT_DONE" verdict.txt
  openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -pass env:STATE_KEY -in copie.pt -out free_bid-tour_4b.pt.enc
  if grep -q "^VERDICT : REUSSI" verdict.txt; then BEST=tour_4b; else BEST=tour_4; fi
  echo "DEPART DU TOUR 5 : $BEST"
  cp "free_bid-$BEST.pt.enc" free_bid-depart_5.pt.enc
  gh release upload checkpoint-latest free_bid-tour_4b.pt.enc free_bid-depart_5.pt.enc --clobber
  start_tour 5
  exit 0
fi
# part=tour_<n> : attend les notes du tour (FREE_MINUTES = leur duree), apprend, juge sur donnes neuves (scripts/search_pilot.py --tour).
# Reussi : table avec l'humain simule, et tour suivant si ci/tours_stop_at (UTC) laisse le temps. tour_0 : essai de la chaine, sans suite.
if [[ "${AB_PART:-}" == tour_* ]]; then
  TOUR="${AB_PART#tour_}"
  if [ "$TOUR" = 0 ]; then WANT=$'marge_bots_961.jsonl.gz\nmarge_IA_961.jsonl.gz'; MIN=2; BUDGET=9; else WANT=$(names "$TOUR"); MIN=10; BUDGET=190; fi
  # tour 8 : bots actuels et notes corrigees (docs/mesures/tour8-20261231.md) ; tour_0 essaie la correction
  BOTS=(); CAL=(); if [ "$TOUR" = 0 ] || [ "$TOUR" -ge 8 ]; then BOTS=(--current-bots); fi; if [ "$TOUR" -ge 8 ]; then BUDGET=200; fi
  if [ "$TOUR" = 0 ] || [ "$TOUR" -ge 8 ]; then CAL=(--calibrate); fi
  fetch_state "$(tour_base "$TOUR")" free_bid.pt
  fetch_cards "$TOUR"; VERSUS=()
  if [ "$TOUR" = 0 ] || [ "$TOUR" -ge 9 ]; then  # adversaire : le tour 8 du jeu, qui n'annonce plus l'etalee
    python -c "import sys, torch; sys.path.insert(0, '.'); from scripts.after_corrector import VARIANTS, shifted; from scripts.train_free_bid import load; torch.save({'net': shifted(load(torch.load('free_bid.pt', map_location='cpu')['net']), *VARIANTS['etalee jamais']).state_dict()}, 'enjeu.pt')"
    VERSUS=(--versus enjeu.pt)
  fi
  python -u scripts/test_search_pilot.py "${BOTS[@]}"
  BEGIN=$(date +%s)
  END=$(( BEGIN + 60 * (FREE_MINUTES + 35) ))
  while :; do
    ASSETS=$(gh release view checkpoint-latest --json assets -q '.assets[]|select(.state=="uploaded")|.name' || true)
    HAVE=$(grep -xF "$WANT" <<< "$ASSETS" || true)
    N=$(grep -c . <<< "$HAVE" || true)
    if [ "$N" -ge "$(wc -l <<< "$WANT")" ] || [ "$(date +%s)" -gt "$END" ]; then break; fi
    sleep 60
  done
  echo "notes presentes : $N"
  # une attente longue ne laisse plus assez des 355 min du run : il se relance, les notes sont pretes
  if [ "$N" -ge "$MIN" ] && [ "$(( ($(date +%s) - BEGIN) / 60 ))" -gt 60 ]; then
    gh workflow run train.yml -f mode=misere_ab -f part="$AB_PART" -f minutes=0
    echo "notes pretes, suite dans un nouveau run"
    exit 0
  fi
  if [ "$N" -lt "$MIN" ]; then echo "ARRET : pas assez de notes"; exit 1; fi
  mkdir -p notes
  for f in $HAVE; do gh release download checkpoint-latest -p "$f" -D notes; done
  python -u scripts/search_pilot.py --tour "$((TOUR == 0 ? 2 : TOUR))" --state free_bid.pt --raw notes/*.jsonl.gz --out copie.pt --minutes "$BUDGET" --goal 0.03 --workers 4 \
    --weights godot_weights_ingame "${BOTS[@]}" "${CAL[@]}" "${CARDS[@]}" "${VERSUS[@]}" | tee verdict.txt
  [ "$TOUR" = 0 ] && exit 0
  openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -pass env:STATE_KEY -in copie.pt -out "free_bid-tour_$TOUR.pt.enc"
  gh release upload checkpoint-latest "free_bid-tour_$TOUR.pt.enc" --clobber
  grep -q "^VERDICT : REUSSI" verdict.txt || { echo "pas de suite"; exit 0; }
  if [ "$TOUR" -ge 8 ]; then echo "un seul tour, pas de suite automatique"; exit 0; fi
  for g in 1 2; do gh workflow run train.yml -f mode=misere_ab -f part="humainpilote_${g}_tour_$TOUR" -f minutes=100000; done
  start_tour $((TOUR + 1))
  exit 0
fi
# part=marge_<bots|IA>_<graine> : marge restante aux encheres de l'IA libre de 11 h (scripts/bid_margin.py). Mesure seule ;
# FREE_MINUTES = donnes (18000 par defaut).
if [[ "${AB_PART:-}" == marge_* ]]; then
  IFS=_ read -r _ TTABLE TSEED <<< "$AB_PART"
  F=free_bid-chaude_aveugle_0.01_0_1.pt.enc
  gh release download checkpoint-latest -p "$F" -D .
  openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:STATE_KEY -in "$F" -out free_bid.pt
  python -u scripts/test_bid_margin.py
  python -u scripts/bid_margin.py --state free_bid.pt --table "$TTABLE" --deals "${FREE_MINUTES:-18000}" --minutes 300 --workers 4 \
    --weights godot_weights_ingame --seed "$TSEED" --raw "$AB_PART.jsonl.gz"
  gh release upload checkpoint-latest "$AB_PART.jsonl.gz" --clobber
  exit 0
fi
# part=pilote_<nom> : une copie de l'IA libre de 11 h apprend les corrections de marge_* (scripts/search_pilot.py). FREE_MINUTES = duree.
if [[ "${AB_PART:-}" == pilote_* ]]; then
  F=free_bid-chaude_aveugle_0.01_0_1.pt.enc
  gh release download checkpoint-latest -p "$F" -p 'marge_*.jsonl.gz' -D .
  openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:STATE_KEY -in "$F" -out free_bid.pt
  python -u scripts/test_search_pilot.py
  python -u scripts/search_pilot.py --state free_bid.pt --raw marge_*.jsonl.gz --out pilote.pt --minutes "${FREE_MINUTES:-50}" --workers 4 \
    --weights godot_weights_ingame
  openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -pass env:STATE_KEY -in pilote.pt -out "free_bid-$AB_PART.pt.enc"
  gh release upload checkpoint-latest "free_bid-$AB_PART.pt.enc" --clobber
  exit 0
fi
# part=entrees_<graine> (scripts/offline_inputs.py) ou variance_<graine> (scripts/grad_variance.py) : mesures sur le reseau d'enchere
# libre de cette graine, jamais modifie.
if [[ "${AB_PART:-}" == entrees_* || "${AB_PART:-}" == variance_* ]]; then
  F="free_bid-chaude_aveugle_0.01_0_${AB_PART#*_}.pt.enc"
  [[ "$AB_PART" == entrees_* ]] && SCRIPT=offline_inputs || SCRIPT=grad_variance
  gh release download checkpoint-latest -p "$F" -D .
  openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:STATE_KEY -in "$F" -out free_bid.pt
  python -u "scripts/$SCRIPT.py" --state free_bid.pt --minutes "${FREE_MINUTES:-20}" --workers 4 --weights godot_weights_ingame --seed "${AB_PART#*_}"
  exit 0
fi
# part=librebid_<chaude|zero>_<oracle|aveugle>_<entropie>_<demi-vie en donnes, 0 = constante>_<graine> : IA d'enchere libre
# (scripts/train_free_bid.py). Etat complet chiffre dans la release, envoye meme si le script plante ; repris s'il existe.
# part=exploit_<graine> : exploiteur parti d'une copie du reseau de 11 h, fige en face (--cible). Meme sauvegarde, meme reprise.
if [[ "${AB_PART:-}" == librebid_* || "${AB_PART:-}" == exploit_* ]]; then
  F="free_bid-${AB_PART#librebid_}.pt.enc"
  CIBLE=()
  if [[ "$AB_PART" == exploit_* ]]; then
    START=chaude CRITIC=aveugle ENTROPY=0.01 HALF=0 SEED="${AB_PART#exploit_}"
    T=free_bid-chaude_aveugle_0.01_0_1.pt.enc
    gh release download checkpoint-latest -p "$T" -D .
    openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:STATE_KEY -in "$T" -out cible.pt
    CIBLE=(--cible cible.pt)
  else
    IFS=_ read -r _ START CRITIC ENTROPY HALF SEED <<< "$AB_PART"
  fi
  python -u scripts/test_free_bid.py
  # pas de tube vers grep -q : il coupe gh, et pipefail fait alors croire que l'etat n'existe pas (graine 2 repartie de zero, 27/12)
  ASSETS=$(gh release view checkpoint-latest --json assets -q '.assets[].name')
  if grep -qxF "$F" <<< "$ASSETS"; then
    gh release download checkpoint-latest -p "$F" -D .
    openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:STATE_KEY -in "$F" -out free_bid.pt
  fi
  keep() {
    [ -f free_bid.pt ] || return 0
    openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -pass env:STATE_KEY -in free_bid.pt -out "$F"
    gh release upload checkpoint-latest "$F" --clobber
  }
  trap keep EXIT
  python -u scripts/train_free_bid.py --minutes "${FREE_MINUTES:-60}" --workers 4 --weights godot_weights_ingame --out free_bid.pt \
    --start "$START" --critic "$CRITIC" --entropy "$ENTROPY" --entropy-half "$HALF" --seed "$SEED" "${CIBLE[@]}"
  exit 0
fi
# A/B des regles de misere de l'ExpertBot (signalement 24/11 Petite Misere). Mesure seule.
# Input minutes = duree ; input part = graine (vide = principale). Chaine (meme graine + 7) tant que
# ci/misere_ab_stop_at (UTC) laisse >= 60 min ; duree = min(330, temps restant - 15).
SEED="${AB_PART:-20261124}"
python -u scripts/petite_misere_ab.py --minutes "${FREE_MINUTES:-300}" --workers 4 --weights godot_weights_ingame --seed "$SEED"
if [ -f ci/misere_ab_stop_at ]; then
  left=$(( ( $(date -u -d "$(cat ci/misere_ab_stop_at)" +%s) - $(date -u +%s) ) / 60 - 15 ))
  [ "$left" -gt 330 ] && left=330
  if [ "$left" -ge 60 ]; then
    gh workflow run train.yml -f mode=misere_ab -f minutes="$left" -f part="$((SEED + 7))"
  else
    echo "arret de la chaine misere_ab : $(cat ci/misere_ab_stop_at)"
  fi
fi
