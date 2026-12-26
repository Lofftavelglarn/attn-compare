"""Gated DeltaNet with the affine beta projection used by NVlabs."""

from dataclasses import dataclass

import torch
from torch import nn

from models._delta_common import DeltaConfig, DeltaModel


@dataclass
class Config(DeltaConfig):
    name: str = "gdn_official"


def build_mixer(config, layer_idx):
    from fla.layers.gated_deltanet import GatedDeltaNet

    mixer = GatedDeltaNet(**config.mixer_options(layer_idx), use_gate=True)
    mixer.b_proj.bias = nn.Parameter(torch.zeros(config.n_head))
    return mixer


class Model(DeltaModel):
    def __init__(self, config):
        super().__init__(config, build_mixer)
