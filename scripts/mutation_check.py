"""Les tests attrapent-ils les bugs ? Ajoute un bug volontaire a la fois dans une copie du projet, lance tous les scripts/test_*.py, dit
lesquels echouent. Liste ecrite avant lancement : docs/mesures/menage-tests-20261231.md. Le projet lui-meme n'est jamais modifie.

Usage : python scripts/mutation_check.py --weights godot_weights_ingame [--share 0/4] [--list]
"""

import argparse
import concurrent.futures
import glob
import os
import shutil
import subprocess
import sys
import tempfile

NO_WEIGHTS = ("test_engine.py", "test_expert_bot.py", "test_jokers.py", "test_dds.py")
# nom, fichier, texte d'origine, texte modifie (toutes les occurrences)
BUGS = [
    ("temoin, aucun changement", "engine/scoring.py", "SOLO_BASE = 5", "SOLO_BASE = 5"),
    ("R1 un Solo 6 rapporte encore plus au-dela de 8 plis", "engine/scoring.py",
     "min(delta, SOLO_CEILING_TRICKS - contract_min)", "delta"),
    ("R2 un Piccolo a 0 pli est compte reussi", "engine/misere.py",
     "won = game.tricks_won[s] == max_tricks", "won = game.tricks_won[s] <= max_tricks"),
    ("R3 passe parole permis plusieurs fois", "engine/bidding.py", 'seat == c["spokesperson"] and not c["parole_passed"]', 'seat == c["spokesperson"]'),
    ("R4 a contrat egal, Pique bat Coeur", "engine/bidding.py", "4 if suit is None else (3 - suit)", "4 if suit is None else suit"),
    ("R5 on peut couper avec la couleur en main", "engine/cards.py",
     "return same_suit if same_suit else list(hand)", "return list(hand)"),
    ("O1 l'observation du jeu montre mal qui a joue dans le pli", "engine/observation.py",
     'out[o["C"] + rel(s) * NUM_CARDS + c] = 1.0', 'out[o["C"] + s * NUM_CARDS + c] = 1.0'),
    ("O2 l'IA d'enchere voit la main d'un autre", "scripts/train_free_bid.py",
     "action, logp, value = ai[seat].act(obs, mask)",
     "obs = torch.tensor(full_observation(b, seat, hands[(seat + 1) % 4]), dtype=torch.float32); action, logp, value = ai[seat].act(obs, mask)"),
    ("N1 les notes de la recherche ont le signe inverse", "scripts/bid_margin.py", "gains[a].append(v - played[0][1])", "gains[a].append(played[0][1] - v)"),
    ("N2 le tirage des mains ignore les annonces du bot", "scripts/bid_margin.py", "SLIP = 0.05", "SLIP = 1.0"),
    ("E1 la reprise d'un run oublie l'optimiseur", "scripts/train_free_bid.py", '        opt.load_state_dict(ck["optimizer"])\n', ""),
    ("E2 l'entrainement de la carte recompense le siege voisin", "scripts/train_free.py",
     "delta = (points[seat] if next_value is None", "delta = (points[(seat + 1) % 4] if next_value is None"),
    ("S1 sans effet : fonction privee renommee", "engine/bidding.py", "_party_count", "_count_parties"),
    ("S2 sans effet : variable locale renommee", "engine/cards.py", "same_suit", "following"),
    ("S3 sans effet : constante calculee autrement", "engine/scoring.py", "SOLO_CEILING_TRICKS = 8 ", "SOLO_CEILING_TRICKS = ABONDANCE_FLOOR - 1 "),
]
EXTRA = {"S3": ("engine/scoring.py", "SOLO_CEILING_TRICKS =", "ABONDANCE_FLOOR = 9\nSOLO_CEILING_TRICKS =")}


def swap(root, path, old, new):
    full = os.path.join(root, path)
    with open(full, encoding="utf8", newline="") as f:
        text = f.read().replace("\r\n", "\n")
    assert old in text, (path, old)
    with open(full, "w", encoding="utf8", newline="") as f:
        f.write(text.replace(old, new))


def run(root, test, weights):
    args = [] if os.path.basename(test) in NO_WEIGHTS else [weights]
    env = {**os.environ, "PYTHONIOENCODING": "utf8"}
    try:
        r = subprocess.run([sys.executable, test] + args, cwd=root, env=env, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return test, "TROP LONG"
    return test, "" if r.returncode == 0 else ((r.stderr.strip() or r.stdout.strip()).splitlines() or ["code %d" % r.returncode])[-1][:160]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="godot_weights_ingame")
    p.add_argument("--share", default="0/1")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--list", action="store_true", help="verifie seulement que chaque bug s'applique")
    a = p.parse_args()
    k, n = map(int, a.share.split("/"))
    for name, path, old, new in BUGS[k::n]:
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "projet")
            shutil.copytree(".", root, ignore=shutil.ignore_patterns(".git", "venv", "__pycache__", "*.enc", "docs", "recordings", "signalements"))
            swap(root, path, old, new)
            if name[:2] in EXTRA:
                swap(root, *EXTRA[name[:2]])
            if a.list:
                compile(open(os.path.join(root, path), encoding="utf8").read(), path, "exec")
                print("applicable : " + name)
                continue
            tests = sorted(t.replace(os.sep, "/") for t in glob.glob("scripts/test_*.py"))
            with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
                failed = [(t, why) for t, why in pool.map(lambda t: run(root, t, a.weights), tests) if why]
        print("=== %s : %s" % (name, "aucun test n'echoue" if not failed else "%d test(s) echouent" % len(failed)), flush=True)
        for t, why in failed:
            print("      %s : %s" % (t, why), flush=True)
    print("MUTATION_CHECK_DONE")


if __name__ == "__main__":
    main()
