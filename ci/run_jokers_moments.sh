#!/usr/bin/env bash
set -euo pipefail
# Mesure seule (G1 06/11) : moments utiles des jokers du joueur (jouer / garder / recycler,
# fin de match) + valeur d'un energie et d'une pioche. Input minutes = duree (defaut 150).
# 8ebd : minutes suffixees par « v » (ex. 90v) = valeur du ⚡ / de la pioche seule (joker_values*).
M="${FREE_MINUTES:-150}"
# 23/11 (iter 17 / 1 acceptation sur 22) : input part = variante.
#   part=confirm : contre-mesure iter 17 (jokers.pt) contre iter 56 (asset chiffre jokers_alt.pt.enc), graines neuves
#   part=bots_alt : moments sous les regles actuelles avec les bots iter 56, sorties joker_moments_alt* (ne touche
#                   pas joker_moments.json, celui du jeu) ; memes graines que la mesure precedente (apparie)
#   part=boss_check (conseil 24/11) : mesure pre-enregistree hybride champion vs heuristique sur les matchs
#                   fossoyeur seuls, graines neuves (scripts/joker_boss_check.py), sorties joker_boss_check*
if [ "${AB_PART:-}" = boss_check ]; then
  python -u scripts/joker_boss_check.py checkpoints_jokers/jokers.pt --boss fossoyeur --minutes "$M" --workers 4 --seed "${GITHUB_RUN_ID:-1}"
  gh release upload checkpoint-latest joker_boss_check.json joker_boss_check.md --clobber
  exit 0
fi
if [ "${AB_PART:-}" = vs_heur_a ] || [ "${AB_PART:-}" = vs_heur_b ]; then
  # 13/12 (55dc, docs/mesures/moine-55dc-equivalent-20261213.md, critere ecrit avant) : iter 38 (jokers.pt)
  # contre bot_wants, graines neuves fixes 82M (a) / 85M (b) ; lire candidat_vs_heuristic
  B=82000000; [ "$AB_PART" = vs_heur_b ] && B=85000000
  python -u scripts/joker_confirm.py checkpoints_jokers/jokers.pt checkpoints_jokers/jokers.pt --minutes "$M" --workers 4 --base "$B" --out "joker_$AB_PART"
  gh release upload checkpoint-latest "joker_$AB_PART.json" "joker_$AB_PART.md" --clobber
  exit 0
fi
if [ "${AB_PART:-}" = vs_heur_c ] || [ "${AB_PART:-}" = vs_heur_d ]; then
  # 25/12 (1886, docs/mesures/refonte-1886-20261225.md, critere ecrit avant) : idem, graines neuves 88M (c) / 101M (d)
  B=88000000; [ "$AB_PART" = vs_heur_d ] && B=101000000
  python -u scripts/joker_confirm.py checkpoints_jokers/jokers.pt checkpoints_jokers/jokers.pt --minutes "$M" --workers 4 --base "$B" --out "joker_$AB_PART"
  gh release upload checkpoint-latest "joker_$AB_PART.json" "joker_$AB_PART.md" --clobber
  exit 0
fi
# 26/12 (b0f7) : l'etat jokers porte l'iteration -1 = copie de l'iter 38 (demarrage a chaud du 25/12).
# Ces mesures ne valent que pour les poids de l'iter 38 exportee : refus si l'empreinte des poids differe.
case "${AB_PART:-}" in vs_heur_[e-h]|maudits|fantome|lot3_[ab]|"") CHECK38=1 ;; *) CHECK38= ;; esac
if [ -n "$CHECK38" ]; then
  python - <<'PY'
import hashlib, torch
c = torch.load("checkpoints_jokers/jokers.pt", map_location="cpu", weights_only=False)
h = hashlib.sha256(b"".join(c["net"][k].numpy().tobytes() for k in sorted(c["net"]))).hexdigest()
print("jokers.pt : iter", c.get("iter"), "poids", h, flush=True)
if h != "1221f1a550db7ebf92c02bd4a9ddedae050d072587b6fbc2fe83552d1c03d277":
    raise SystemExit("REFUS : ce ne sont pas les poids de l'iter 38 exportee")
print("POIDS_ITER38_OK", flush=True)
PY
fi
if [ "${AB_PART:-}" = vs_heur_e ] || [ "${AB_PART:-}" = vs_heur_f ]; then
  # 26/12 (b0f7, docs/mesures/skill-cc0e-20261226.md, critere ecrit avant) : graines neuves 112M (e) / 124M (f)
  B=112000000; [ "$AB_PART" = vs_heur_f ] && B=124000000
  python -u scripts/joker_confirm.py checkpoints_jokers/jokers.pt checkpoints_jokers/jokers.pt --minutes "$M" --workers 4 --base "$B" --out "joker_$AB_PART"
  gh release upload checkpoint-latest "joker_$AB_PART.json" "joker_$AB_PART.md" --clobber
  exit 0
fi
# 27/12 (d6eb, docs/mesures/lot3-d6eb-20261227.md, critere ecrit avant) : graines neuves
case "${AB_PART:-}" in
  vs_heur_g|vs_heur_h)
    B=136000000; [ "$AB_PART" = vs_heur_h ] && B=148000000
    python -u scripts/joker_confirm.py checkpoints_jokers/jokers.pt checkpoints_jokers/jokers.pt --minutes "$M" --workers 4 --base "$B" --out "joker_$AB_PART"
    gh release upload checkpoint-latest "joker_$AB_PART.json" "joker_$AB_PART.md" --clobber
    exit 0 ;;
  maudits)
    python -u scripts/curse_ab.py --minutes "$M" --workers 4 --seed 160000000
    gh release upload checkpoint-latest curse_ab.json curse_ab.md --clobber
    exit 0 ;;
  fantome)
    # 27/12 (5beb, docs/mesures/fantome-5beb-20261227.md, critere ecrit avant) : Joueur Fantome refait seul
    python -u scripts/curse_ab.py --minutes "$M" --workers 4 --seed 190000000 --ids joueur_fantome2 --out fantome_ab
    gh release upload checkpoint-latest fantome_ab.json fantome_ab.md --clobber
    exit 0 ;;
  lot3_a|lot3_b)
    S=170000000; [ "$AB_PART" = lot3_b ] && S=180000000
    python -u scripts/joker_moments.py --minutes "$M" --workers 4 --k 2 --seed "$S" --out-prefix "joker_moments_$AB_PART" \
      --only regard_furtif2,addition3,cartes_sur_table3,miroir2,pourboire2,impasse,renonce,compte_juste,sacrifice,coup_d_oeil2
    gh release upload checkpoint-latest "joker_moments_$AB_PART.json" "joker_moments_${AB_PART}_summary.md" --clobber
    exit 0 ;;
esac
if [ -n "${AB_PART:-}" ]; then
  gh release download checkpoint-latest -p jokers_alt.pt.enc -D /tmp --clobber
  openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:STATE_KEY -in /tmp/jokers_alt.pt.enc -out /tmp/jokers_alt.pt
  if [ "$AB_PART" = confirm ]; then
    python -u scripts/joker_confirm.py checkpoints_jokers/jokers.pt /tmp/jokers_alt.pt --minutes "$M" --workers 4       --seed "${GITHUB_RUN_ID:-1}"
    gh release upload checkpoint-latest joker_confirm.json joker_confirm.md --clobber
  elif [ "$AB_PART" = confirm_night ]; then
    # 24/11 : chaine en fin de nuit jokers : champion de la nuit (jokers.pt) contre jokers_alt (iter 17), graines neuves
    python -u scripts/joker_confirm.py checkpoints_jokers/jokers.pt /tmp/jokers_alt.pt --minutes "$M" --workers 4       --seed "$(( ${GITHUB_RUN_ID:-1} + 1 ))" --out joker_confirm_night
    gh release upload checkpoint-latest joker_confirm_night.json joker_confirm_night.md --clobber
  elif [ "$AB_PART" = bots_alt ]; then
    python -u scripts/joker_moments.py --minutes "$M" --workers 4 --k 2 --checkpoint /tmp/jokers_alt.pt --matches 5440 --out-prefix joker_moments_alt
    gh release upload checkpoint-latest joker_moments_alt.json joker_moments_alt_summary.md --clobber
    gh release download checkpoint-latest -p joker_moments.json --clobber || true
    python -u scripts/joker_report.py --cur joker_moments_alt.json --prev joker_moments.json --out joker_report_alt.md || true
    [ -f joker_report_alt.md ] && gh release upload checkpoint-latest joker_report_alt.md --clobber || true
  else
    echo "part inconnu : $AB_PART"; exit 1
  fi
  exit 0
fi
# 10/11 (conseil) : minutes suffixees par « s » (ex. 150s) = graines NEUVES (run id) pour confirmer un ecart.
SEED_ARG=()
if [[ "$M" == *s ]]; then M="${M%s}"; SEED_ARG=(--seed "$(( ${GITHUB_RUN_ID:-1} % 100000000 + 7000000 ))"); fi
if [[ "$M" == *e ]]; then
  # 16/11 (whist-4-it) : minutes suffixees par « e » = decomposition des moteurs (scripts/joker_engines.py)
  python -u scripts/joker_engines.py --minutes "${M%e}" --workers 4 --k 2
  gh release upload checkpoint-latest joker_engines.json joker_engines_summary.md --clobber
elif [[ "$M" == *v ]]; then
  python -u scripts/joker_moments.py --minutes "${M%v}" --workers 4 --k 2 --value-only
  gh release upload checkpoint-latest joker_values.json joker_values_summary.md --clobber
else
  # 09/11 : rapport d'equilibrage par lot (scripts/joker_report.py) contre la mesure precedente.
  gh release download checkpoint-latest -p joker_moments.json -O prev_joker_moments.json --clobber || true
  python -u scripts/joker_moments.py --minutes "$M" --workers 4 --k 2 "${SEED_ARG[@]}"
  gh release upload checkpoint-latest joker_moments.json joker_moments_summary.md --clobber
  python -u scripts/joker_report.py --cur joker_moments.json --prev prev_joker_moments.json || true
  [ -f prev_joker_moments.json ] && cp prev_joker_moments.json joker_moments_prev.json || true
  gh release upload checkpoint-latest joker_report.md --clobber || true
  [ -f joker_moments_prev.json ] && gh release upload checkpoint-latest joker_moments_prev.json --clobber || true
fi
