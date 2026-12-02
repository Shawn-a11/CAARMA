"""encoder slot. Each wraps the existing model code unchanged; only the construction moves to config."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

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


@dataclass(frozen=True)
class ReDimNet2Params:
    embedding_dim: int = 192
    checkpoint_file: str = "b6-vox2-lm.pt"      # official v1.0.0 release asset, looked up in data.model_cache_dir
    checkpoint_sha256: str = "bc45f032099f3c9f0fb6ad756bca23daeeba456d00c515056e388824ef36f41b"
    pretrained: bool = True                     # False: random init with `config` (tests only)
    config: Optional[Dict[str, Any]] = None     # model config when not pretrained (None = ReDimNet2Wrap defaults)
    mode: str = "full"                          # full: train everything | frozen: no updates, eval mode (fixed
                                                #   BatchNorm stats) | lora: frozen base + LoRA adapters
    lora_rank: int = 8
    lora_alpha: float = 16.0
    output_head: bool = False                   # trainable linear layer on the embedding, initialised to the identity
                                                #   (step 0 = the base model). Kept at inference. With mode: frozen
                                                #   it is the only part of the encoder that can learn.

    def check(self) -> None:
        if self.mode not in ("full", "frozen", "lora"):
            raise ConfigError("encoder/redimnet2: mode must be full, frozen or lora")
        if self.pretrained and len(self.checkpoint_sha256) != 64:
            raise ConfigError("encoder/redimnet2: a pretrained checkpoint needs its sha256")
        if self.lora_rank < 1 or self.lora_alpha <= 0:
            raise ConfigError("encoder/redimnet2: lora_rank >= 1 and lora_alpha > 0")


def _sha256(path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@register("encoder", "redimnet2")
class ReDimNet2(SpeakerEncoder):
    """Official ReDimNet2 (PalabraAI/redimnet2 @ cdc8756, third_party/redimnet2_official, MIT); raw waveform input,
    so pair it with `features: waveform`. B6 Vox2-LM reaches 0.29% Vox1-O EER in the paper."""

    Params = ReDimNet2Params

    def __init__(self, params: ReDimNet2Params, model_cache_dir: str = "", **_):
        super().__init__()
        import sys
        from pathlib import Path
        here = Path(__file__).resolve()
        root = next(
            (p / "third_party" / "redimnet2_official" for p in (*here.parents, Path.cwd())
             if (p / "third_party" / "redimnet2_official").is_dir()),
            here.parents[3] / "third_party" / "redimnet2_official",
        )
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from redimnet2.redimnet2 import ReDimNet2Wrap
        self.p = params
        if params.pretrained:
            path = Path(model_cache_dir or ".") / params.checkpoint_file
            if not path.is_file():
                raise FileNotFoundError(f"ReDimNet2 checkpoint not found: {path}")
            digest = _sha256(path)
            if digest != params.checkpoint_sha256:
                raise RuntimeError(f"ReDimNet2 checkpoint sha256 {digest} != {params.checkpoint_sha256}")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            config = dict(payload["model_config"])
            self.net = ReDimNet2Wrap(**config)
            result = self.net.load_state_dict(payload["state_dict"])
            if result.missing_keys or result.unexpected_keys:
                raise RuntimeError(f"ReDimNet2 checkpoint did not load exactly: {result}")
        else:
            # The upstream default causal=False is rejected by its own constructor ('full' | 'only_1d' | 'none');
            # released checkpoints carry causal='none' in their model_config.
            config = {"causal": "none", **dict(params.config or {})}
            self.net = ReDimNet2Wrap(**config)
        self.embedding_dim = int(config.get("embed_dim", 192))
        if self.embedding_dim != params.embedding_dim:
            raise ConfigError(f"encoder/redimnet2: checkpoint gives {self.embedding_dim}-d, config says "
                              f"{params.embedding_dim}")
        self.lora_layers = 0
        if params.mode == "frozen":
            self.net.requires_grad_(False)
        elif params.mode == "lora":
            from caarma.components.lora import add_lora
            self.lora_layers = add_lora(self.net, params.lora_rank, params.lora_alpha)
        self.head = None
        if params.output_head:
            with torch.random.fork_rng(devices=[]):
                self.head = torch.nn.Linear(self.embedding_dim, self.embedding_dim)
            torch.nn.init.eye_(self.head.weight)
            torch.nn.init.zeros_(self.head.bias)
        self.train()

    # Modules allowed to stay in eval mode while the task trains (checked by the trainer).
    @property
    def eval_prefixes(self):
        if self.p.mode == "frozen":
            return ("net",)
        if self.p.mode == "lora":
            return tuple(f"net.{name}" for name, module in self.net.named_modules()
                         if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)))
        return ()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.p.mode == "frozen":
            self.net.eval()                       # fixed BatchNorm statistics for a frozen encoder
        elif self.p.mode == "lora" and mode:
            for module in self.net.modules():     # frozen base: keep its normalisation statistics fixed
                if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                    module.eval()
        return self

    def forward(self, features):
        waveform = features
        if waveform.ndim == 3 and waveform.size(1) == 1:
            waveform = waveform.squeeze(1)
        embedding = self.net(waveform)
        return embedding if self.head is None else self.head(embedding)
