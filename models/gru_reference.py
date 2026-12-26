"""Reference GRU initialization and full vocabulary projection."""

from dataclasses import dataclass

from models._reference_common import RecurrentReferenceConfig, ReferenceInitialization
from models.gru import GRUModel


@dataclass
class GRUReferenceConfig(RecurrentReferenceConfig):
    name: str = "gru_reference"


class GRUReferenceModel(ReferenceInitialization, GRUModel):
    """Keep the original gru.* checkpoint keys."""
