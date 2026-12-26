"""Kimi Delta Attention without an output-gate bias."""

from dataclasses import dataclass

from models._delta_common import DeltaConfig, DeltaModel


@dataclass
class Config(DeltaConfig):
    name: str = "kda_official"


def build_mixer(config, layer_idx):
    from fla.layers.kda import KimiDeltaAttention

    mixer = KimiDeltaAttention(**config.mixer_options(layer_idx), safe_gate=False)
    mixer.g_proj[1].bias = None
    return mixer


class Model(DeltaModel):
    def __init__(self, config):
        super().__init__(config, build_mixer)
