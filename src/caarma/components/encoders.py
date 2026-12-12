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
        self.num_blocks = params.num_blocks
        self.mid_dim = params.output_size
        self.net = conformer_cat(n_mels=n_mels, num_blocks=params.num_blocks, output_size=params.output_size,
                                 embedding_dim=params.embedding_dim, input_layer=params.input_layer,
                                 pos_enc_layer_type=params.pos_enc_layer_type)

    def forward(self, features):
        return self.net(features)

    def _run_prefix(self, features: torch.Tensor, layer_idx: int):
        """Run subsampling + Conformer blocks 0..layer_idx (inclusive), returning mid-layer frames and masks."""
        from model.MFA_Conformer import add_optional_chunk_mask, make_pad_mask

        conf = self.net.conformer
        n_blocks = len(conf.encoders)
        if not 0 <= layer_idx < n_blocks:
            raise ValueError(f"MFAConformer layer_idx={layer_idx} out of range [0, {n_blocks - 1}]")
        feat = features.squeeze(1)
        lens = torch.round(torch.ones(feat.shape[0], device=feat.device) * feat.shape[1]).int()
        masks = ~make_pad_mask(lens).unsqueeze(1)
        if conf.global_cmvn is not None:
            feat = conf.global_cmvn(feat)
        xs, pos_emb, masks = conf.embed(feat, masks)
        mask_pad = masks
        chunk_masks = add_optional_chunk_mask(
            xs, masks, conf.use_dynamic_chunk, conf.use_dynamic_left_chunk,
            0, conf.static_chunk_size, -1,
        )
        prefix_out = []
        for idx in range(layer_idx + 1):
            xs, chunk_masks, _ = conf.encoders[idx](xs, chunk_masks, pos_emb, mask_pad)
            prefix_out.append(xs)
        return xs, prefix_out, chunk_masks, pos_emb, mask_pad

    def extract_mid_summary(
        self, features: torch.Tensor, layer_idx: int, *, include_log_std: bool = False
    ) -> torch.Tensor:
        """Return temporal-mean mid-layer representation (B, D), or [mean, log_std] (B, 2D) for AdaIN/FiLM."""
        xs, _, _, _, _ = self._run_prefix(features, layer_idx)
        xs_f = xs.float()
        mu = xs_f.mean(dim=1)
        if not include_log_std:
            return mu
        log_std = xs_f.std(dim=1, unbiased=False).clamp(min=1e-4).log()
        return torch.cat([mu, log_std], dim=-1)

    def forward_with_mid_shift(self, features: torch.Tensor, layer_idx: int, shift_fn):
        """Run clean + pre-pooling shifted branches sharing blocks 0..layer_idx and a single 2B tail forward.

        Returns ``(clean_emb, shifted_emb)`` where ``shifted_emb`` is ``None`` if ``shift_fn`` returns ``None``.
        """
        conf = self.net.conformer
        xs, prefix_out, chunk_masks, pos_emb, mask_pad = self._run_prefix(features, layer_idx)
        try:
            delta = shift_fn(xs, prefix_out)
        except TypeError:
            delta = shift_fn(xs)

        def _apply_bn_clean_stats(bn_mod: torch.nn.Module, pooled: torch.Tensor, bsz: int) -> torch.Tensor:
            """Update BatchNorm running stats using only the clean half with zero in-place buffer mutations."""
            if not bn_mod.training:
                return bn_mod(pooled)
            clean_out = bn_mod(pooled[:bsz])
            # Locate the underlying PyTorch _BatchNorm (works for both nn.BatchNorm1d and SpeechBrain BatchNorm1d)
            inner = getattr(bn_mod, "norm", bn_mod)
            if isinstance(inner, torch.nn.modules.batchnorm._BatchNorm):
                shifted_out = torch.nn.functional.batch_norm(
                    pooled[bsz:],
                    running_mean=None,
                    running_var=None,
                    weight=inner.weight,
                    bias=inner.bias,
                    training=True,
                    momentum=0.0,
                    eps=inner.eps,
                )
            else:
                shifted_out = bn_mod(pooled[bsz:])
            return torch.cat([clean_out, shifted_out], dim=0)

        def _finish(
            all_outs: list[torch.Tensor],
            split_bn_bsz: Optional[int] = None,
            valid_lengths: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            cat = torch.cat(all_outs, dim=-1)
            if conf.normalize_before:
                cat = conf.after_norm(cat)
            if valid_lengths is not None and split_bn_bsz is not None:
                t_max = max(1, cat.shape[1])
                clean_rel = torch.ones(split_bn_bsz, device=cat.device, dtype=torch.float32)
                shifted_rel = valid_lengths.to(device=cat.device, dtype=torch.float32) / float(t_max)
                rel_lens = torch.cat([clean_rel, shifted_rel], dim=0).clamp(min=1.0 / float(t_max), max=1.0)
                pooled = self.net.pooling(cat.permute(0, 2, 1), lengths=rel_lens)
            else:
                pooled = self.net.pooling(cat.permute(0, 2, 1))
            if split_bn_bsz is not None:
                normed = _apply_bn_clean_stats(self.net.bn, pooled, split_bn_bsz)
            else:
                normed = self.net.bn(pooled)
            return self.net.fc(normed.permute(0, 2, 1)).squeeze(1)

        if delta is None:
            out = list(prefix_out)
            cur = xs
            for layer in conf.encoders[layer_idx + 1:]:
                cur, chunk_masks, _ = layer(cur, chunk_masks, pos_emb, mask_pad)
                out.append(cur)
            return _finish(out), None

        # Support either (a) tensor shift delta on xs (real-speaker session shift) or
        # (b) dict {"xs_shifted": (B,T',D), "prefix_shifted": list[(B,T',D)], "valid_lengths": optional (B,)}
        # for Layer-3 acoustic virtual speakers so prefix layers, upper Conformer attention/conv masks,
        # and AttentiveStatisticsPooling respect true cropped segment durations rather than tiled repetitions.
        valid_lengths: Optional[torch.Tensor] = None
        if isinstance(delta, dict):
            xs_shifted = delta["xs_shifted"].to(dtype=xs.dtype, device=xs.device)
            prefix_shifted = [h.to(dtype=xs.dtype, device=xs.device) for h in delta["prefix_shifted"]]
            raw_vl = delta.get("valid_lengths")
            if raw_vl is not None:
                valid_lengths = raw_vl.to(device=xs.device, dtype=torch.long).clamp(min=1, max=xs.shape[1])
            all_outs = [
                torch.cat([h_c, h_s], dim=0)
                for h_c, h_s in zip(prefix_out[:-1], prefix_shifted, strict=True)
            ]
        else:
            delta_frames = delta.unsqueeze(1) if delta.ndim == 2 else delta
            xs_shifted = xs + delta_frames.to(dtype=xs.dtype, device=xs.device)
            all_outs = [torch.cat([h, h], dim=0) for h in prefix_out[:-1]]

        cur = torch.cat([xs, xs_shifted], dim=0)
        if valid_lengths is not None:
            shifted_mask_pad = (
                torch.arange(xs.shape[1], device=xs.device).unsqueeze(0) < valid_lengths.unsqueeze(1)
            ).unsqueeze(1)
            shifted_chunk_masks = chunk_masks & shifted_mask_pad
            cm2 = torch.cat([chunk_masks, shifted_chunk_masks], dim=0)
            mp2 = torch.cat([mask_pad, shifted_mask_pad], dim=0)
        else:
            cm2 = torch.cat([chunk_masks, chunk_masks], dim=0)
            mp2 = torch.cat([mask_pad, mask_pad], dim=0)
        # pos_emb has shape (1, 2*T'-1, D) or (1, T', D) and broadcasts across batch dimension.
        all_outs.append(cur)
        for layer in conf.encoders[layer_idx + 1:]:
            cur, cm2, _ = layer(cur, cm2, pos_emb, mp2)
            all_outs.append(cur)
        bsz = xs.shape[0]
        both = _finish(all_outs, split_bn_bsz=bsz, valid_lengths=valid_lengths)
        return both[:bsz], both[bsz:]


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
