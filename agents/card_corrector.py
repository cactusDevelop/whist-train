"""Correcteur du jeu de la carte : garde la carte du jeu, sauf si un reseau prevoit qu'une autre rapporte nettement plus.

Entree : observation du siege + carte du jeu (une case sur 52). Sortie : gain prevu de chaque carte sur celle du jeu, en points / SCALE.
Un reseau par role condamne au banc de fautes ; entrainement : scripts/train_card.py."""

import numpy as np
import torch

from agents.network import PolicyValueNet
from engine.cards import NUM_CARDS
from engine.observation import OBS_DIM, build_fast_into

INPUT_DIM = OBS_DIM + NUM_CARDS
SCALE = 20.0


def new_net():
    return PolicyValueNet(INPUT_DIM, NUM_CARDS)


def inputs(game, seat, base):
    x = np.zeros(INPUT_DIM, dtype=np.float32)
    build_fast_into(x[:OBS_DIM], game, seat)
    x[OBS_DIM + base] = 1.0
    return x


def gains(net, x, mask, base):
    """Gain prevu en points, 0 pour la carte du jeu, -inf pour une carte interdite. Lots : x (n, INPUT_DIM), mask (n, 52), base (n,)."""
    out = net(x)[0]
    return ((out - out.gather(1, base[:, None])) * SCALE).masked_fill(~mask, float("-inf"))


def correct(part, game, seat, base):
    """part : {"net", "seuil"} de ce role, ou None."""
    if part is None:
        return base
    mask = torch.tensor(game.legal_action_mask(seat), dtype=torch.bool)[None]
    with torch.no_grad():
        g = gains(part["net"], torch.from_numpy(inputs(game, seat, base))[None], mask, torch.tensor([base]))[0]
    card = int(g.argmax())
    return card if g[card] > part["seuil"] else base


def load(path):
    """-> {role: {"net", "seuil"}} ; les roles sans gain confirme n'y sont pas."""
    parts = {}
    for role, p in torch.load(path, map_location="cpu", weights_only=True).items():
        net = new_net()
        net.load_state_dict(p["net"])
        parts[role] = {"net": net.eval(), "seuil": p["seuil"]}
    return parts
