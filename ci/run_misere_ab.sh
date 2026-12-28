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
# part=humainpilote_<graine> : table avec l'humain simule, la copie du pilote a la place de l'IA de 11 h. Mesure seule.
if [[ "${AB_PART:-}" == humainpilote_* ]]; then
  TSEED="${AB_PART#*_}"
  for F in free_bid-chaude_aveugle_0.01_0_1 free_bid-pilote_1; do
    gh release download checkpoint-latest -p "$F.pt.enc" -D .
    openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:STATE_KEY -in "$F.pt.enc" -out "$F.pt"
  done
  python -c "import torch; a = torch.load('free_bid-chaude_aveugle_0.01_0_1.pt', map_location='cpu'); a['net'] = torch.load('free_bid-pilote_1.pt', map_location='cpu')['net']; torch.save(a, 'free_bid.pt')"
  python -u scripts/test_free_bid_table.py
  python -u scripts/free_bid_table.py --state free_bid.pt --mode humain --deals "${FREE_MINUTES:-100000}" --workers 4 --weights godot_weights_ingame --seed "$TSEED" \
    --raw "table_humainpilote_$TSEED.csv.gz"
  gh release upload checkpoint-latest "table_humainpilote_$TSEED.csv.gz" --clobber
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
