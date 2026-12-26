"""Explicit model registry: config schema plus one concrete builder per model."""

from core.config import ModelConfig
from models.attention_design import Config as AttentionConfig
from models.attention_design import build_model as build_attention
from models.gdn2_official import Config as OfficialGDN2Config
from models.gdn2_official import Model as OfficialGDN2Model
from models.gdn_official import Config as GDNConfig
from models.gdn_official import Model as GDNModel
from models.gru import GRUModel
from models.gru_reference import GRUReferenceConfig, GRUReferenceModel
from models.kda_official import Config as KDAConfig
from models.kda_official import Model as KDAModel
from models.lstm import build_model as build_lstm
from models.lstm_reference import LSTMReferenceConfig, LSTMReferenceModel
from models.mamba2 import Config as Mamba2Config
from models.mamba2 import Model as Mamba2Model
from models.mamba3 import Config as Mamba3Config
from models.mamba3 import Model as Mamba3Model
from models.positional import Config as PositionalConfig
from models.positional import build_model as build_positional
from models.xlstm_flashrnn import Config as XLSTMSLSTMConfig
from models.xlstm_flashrnn import Model as XLSTMSLSTMModel


MODELS = {
    "lstm": (ModelConfig, build_lstm),
    "gru": (ModelConfig, GRUModel),
    "lstm_reference": (LSTMReferenceConfig, LSTMReferenceModel),
    "gru_reference": (GRUReferenceConfig, GRUReferenceModel),
    "positional": (PositionalConfig, build_positional),
    "attention_design": (AttentionConfig, build_attention),
    "gdn_official": (GDNConfig, GDNModel),
    "kda_official": (KDAConfig, KDAModel),
    "gdn2_official": (OfficialGDN2Config, OfficialGDN2Model),
    "mamba2": (Mamba2Config, Mamba2Model),
    "mamba3": (Mamba3Config, Mamba3Model),
    "xlstm_slstm": (XLSTMSLSTMConfig, XLSTMSLSTMModel),
}


def get_model(name):
    try:
        return MODELS[name]
    except KeyError:
        raise ValueError(
            f"unknown model {name!r}; choose one of: {', '.join(MODELS)}"
        ) from None
