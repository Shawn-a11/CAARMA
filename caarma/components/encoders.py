"""encoder slot. Each wraps the existing model code unchanged; only the construction moves to config."""

from __future__ import annotations

from dataclasses import dataclass

from caarma.components.base import SpeakerEncoder
from caarma.registry import ConfigError, register


@dataclass(frozen=True)
class MFAConformerParams:
    embedding_dim: int = 192
    num_blocks: int = 6
    output_size: int = 256
    input_layer: str = "conv2d2"
    pos_enc_layer_type: str = "rel_pos"


@register("encoder", "mfa_conformer")
class MFAConformer(SpeakerEncoder):
    """MFA-Conformer, the CAARMA baseline encoder (model/MFA_Conformer.py)."""

    Params = MFAConformerParams

    def __init__(self, params: MFAConformerParams, n_mels: int = 80, **_):
        super().__init__()
        from model.MFA_Conformer import conformer_cat
        self.embedding_dim = params.embedding_dim
        self.net = conformer_cat(n_mels=n_mels, num_blocks=params.num_blocks, output_size=params.output_size,
                                 embedding_dim=params.embedding_dim, input_layer=params.input_layer,
                                 pos_enc_layer_type=params.pos_enc_layer_type)

    def forward(self, features):
        return self.net(features)


@dataclass(frozen=True)
class EcapaParams:
    embedding_dim: int = 192
    channel: int = 512          # 1024 = ECAPA-large

    def check(self) -> None:
        if self.channel not in (512, 1024):
            raise ConfigError("encoder/ecapa_tdnn: channel must be 512 or 1024")


@register("encoder", "ecapa_tdnn")
class EcapaTDNN(SpeakerEncoder):
    Params = EcapaParams

    def __init__(self, params: EcapaParams, n_mels: int = 80, **_):
        super().__init__()
        from model.ECAPA_TDNN import ecapa_tdnn
        self.embedding_dim = params.embedding_dim
        self.net = ecapa_tdnn(n_mels=n_mels, embedding_dim=params.embedding_dim, channel=params.channel)

    def forward(self, features):
        return self.net(features)
