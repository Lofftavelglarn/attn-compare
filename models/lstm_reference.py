"""Reference LSTM initialization and full vocabulary projection."""

from dataclasses import dataclass

from models._reference_common import RecurrentReferenceConfig, ReferenceInitialization
from models.lstm import LSTMModel


@dataclass
class LSTMReferenceConfig(RecurrentReferenceConfig):
    name: str = "lstm_reference"


class LSTMReferenceModel(ReferenceInitialization, LSTMModel):
    """Keep the original lstm.* checkpoint keys."""
