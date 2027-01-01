"""A small trainable addition to Chatterbox's language model (LoRA), so a voice can be learned on a laptop."""
import math

import torch
from torch import nn


class Added(nn.Module):
    def __init__(self, base, rank: int, drop: float):
        super().__init__()
        self.base, self.drop = base, nn.Dropout(drop)
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.drop(x) @ self.A.T @ self.B.T


def add(model, rank: int = 32, drop: float = 0.05) -> list:
    """Put the addition next to every layer and return what can be trained."""
    parameters = []
    for layer in model.tfmr.layers:
        for holder, names in ((layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")), (layer.mlp, ("gate_proj", "up_proj", "down_proj"))):
            for name in names:
                added = Added(getattr(holder, name), rank, drop)
                setattr(holder, name, added)
                parameters += [added.A, added.B]
    return parameters


def state(model) -> dict:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n.endswith((".A", ".B"))}


def merge(model, path) -> None:
    """Add what was learned into the model's own weights."""
    learned, parts = torch.load(path, map_location="cpu", weights_only=True), dict(model.named_modules())
    for name in [k[:-2] for k in learned if k.endswith(".A")]:
        weight = parts[name].weight
        weight.data += (learned[f"{name}.B"] @ learned[f"{name}.A"]).to(weight.device, weight.dtype)
