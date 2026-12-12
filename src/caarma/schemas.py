"""Pydantic v2 typed schemas for CAARMA configs and all 7 swappable component slots.

Provides:
  * Strict runtime validation (``extra="forbid"``, no bool-as-number or str-as-number coercion);
  * Range constraints and cross-field validators for every built-in component;
  * Discriminated unions (picking each slot's class by ``name`` — also accepting ``type`` as an alias);
  * Torch-free validation of all built-in components (catches bad YAML before spending GPU time);
  * JSON Schema export (``export_json_schema()``) for IDE completion and CI checks.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from caarma.registry import ConfigError


# ----------------------------------------------------------------------------------- strict scalar types
def _check_strict_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"expected an integer, got {type(value).__name__} {value!r}")
    return value


def _check_strict_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected a number, got {type(value).__name__} {value!r}")
    return float(value)


def _check_strict_bool(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"expected a boolean, got {type(value).__name__} {value!r}")
    return value


def _check_strict_str(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"expected a string, got {type(value).__name__} {value!r}")
    return value


StrictIntVal = Annotated[int, BeforeValidator(_check_strict_int)]
StrictFloatVal = Annotated[float, BeforeValidator(_check_strict_float)]
StrictBoolVal = Annotated[bool, BeforeValidator(_check_strict_bool)]
StrictStrVal = Annotated[str, BeforeValidator(_check_strict_str)]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ----------------------------------------------------------------------------------- component param schemas
class EmptyParamsSchema(_StrictModel):
    pass


# --- dataset ---
class ManifestAudioParamsSchema(_StrictModel):
    crop_seconds: StrictFloatVal = 3.0
    sample_rate: StrictIntVal = 16000
    shuffle: StrictBoolVal = True
    eval_workers: StrictIntVal = 10

    @model_validator(mode="after")
    def _check(self) -> ManifestAudioParamsSchema:
        if self.crop_seconds <= 0 or self.sample_rate <= 0:
            raise ValueError("dataset/manifest_audio: crop_seconds and sample_rate must be positive")
        return self


# --- features ---
class FbankParamsSchema(_StrictModel):
    sample_rate: StrictIntVal = 16000
    n_fft: StrictIntVal = 512
    win_length: StrictIntVal = 400
    hop: StrictIntVal = 160
    n_mels: StrictIntVal = 80
    coef: StrictFloatVal = 0.97

    @model_validator(mode="after")
    def _check(self) -> FbankParamsSchema:
        if self.win_length > self.n_fft:
            raise ValueError("features/fbank: win_length cannot exceed n_fft")
        return self


# --- encoder ---
class MFAConformerParamsSchema(_StrictModel):
    embedding_dim: StrictIntVal = 192
    num_blocks: StrictIntVal = 6
    output_size: StrictIntVal = 256
    input_layer: StrictStrVal = "conv2d2"
    pos_enc_layer_type: StrictStrVal = "rel_pos"


class EcapaParamsSchema(_StrictModel):
    embedding_dim: StrictIntVal = 192
    channel: StrictIntVal = 512

    @model_validator(mode="after")
    def _check(self) -> EcapaParamsSchema:
        if self.channel not in (512, 1024):
            raise ValueError("encoder/ecapa_tdnn: channel must be 512 or 1024")
        return self


class ReDimNet2ParamsSchema(_StrictModel):
    embedding_dim: StrictIntVal = 192
    checkpoint_file: StrictStrVal = "b6-vox2-lm.pt"
    checkpoint_sha256: StrictStrVal = "bc45f032099f3c9f0fb6ad756bca23daeeba456d00c515056e388824ef36f41b"
    pretrained: StrictBoolVal = True
    config: dict[str, Any] | None = None
    mode: Literal["full", "frozen", "lora"] = "full"
    lora_rank: StrictIntVal = 8
    lora_alpha: StrictFloatVal = 16.0
    output_head: StrictBoolVal = False

    @model_validator(mode="after")
    def _check(self) -> ReDimNet2ParamsSchema:
        if self.pretrained and len(self.checkpoint_sha256) != 64:
            raise ValueError("encoder/redimnet2: a pretrained checkpoint needs its sha256")
        if self.lora_rank < 1 or self.lora_alpha <= 0:
            raise ValueError("encoder/redimnet2: lora_rank >= 1 and lora_alpha > 0")
        return self


# --- loss ---
class AMSoftmaxParamsSchema(_StrictModel):
    margin: StrictFloatVal = 0.2
    scale: StrictFloatVal = 30.0

    @model_validator(mode="after")
    def _check(self) -> AMSoftmaxParamsSchema:
        if not 0 <= self.margin < 1 or self.scale <= 0:
            raise ValueError("loss/am_softmax: 0 <= margin < 1 and scale > 0")
        return self


# --- generator ---
class DistributionParamsSchema(_StrictModel):
    noise: Literal["gaussian", "residual"] = "gaussian"
    fit_epoch: StrictIntVal = 16
    seed: StrictIntVal = 42
    min_utterances: StrictIntVal = 2
    held_out: StrictFloatVal = 0.02

    @model_validator(mode="after")
    def _check(self) -> DistributionParamsSchema:
        if self.fit_epoch < 0 or self.min_utterances < 1 or not 0 <= self.held_out < 0.5:
            raise ValueError("generator/distribution: fit_epoch >= 0, min_utterances >= 1, 0 <= held_out < 0.5")
        return self


class CRPParamsSchema(_StrictModel):
    alpha: StrictFloatVal = 1.0
    topk: StrictIntVal = 4
    max_factor: StrictIntVal = 4
    bank_size: StrictIntVal = 10
    source_policy: Literal["fresh_both", "legacy"] = "fresh_both"
    source_history_size: StrictIntVal = 4
    fresh_start_epoch: StrictIntVal = 1
    t: StrictFloatVal = 0.5
    interpolation: Literal["lerp", "slerp"] = "lerp"
    refresh_in_g_step: StrictBoolVal = False

    @model_validator(mode="after")
    def _check(self) -> CRPParamsSchema:
        if self.alpha <= 0 or self.topk < 1 or self.max_factor < 1 or self.bank_size < 1:
            raise ValueError("generator/crp: alpha > 0, topk >= 1, max_factor >= 1, bank_size >= 1")
        return self


class RepulsorDiffusionParamsSchema(_StrictModel):
    fit_epoch: StrictIntVal = 16
    placement_steps: StrictIntVal = 100
    placement_lr: StrictFloatVal = 0.01
    iterations: StrictIntVal = 4000
    batch: StrictIntVal = 2048
    lr: StrictFloatVal = 1e-3
    hidden: StrictIntVal = 512
    seed: StrictIntVal = 42
    held_out: StrictFloatVal = 0.02

    @model_validator(mode="after")
    def _check(self) -> RepulsorDiffusionParamsSchema:
        if self.fit_epoch < 0 or self.placement_steps < 0 or self.iterations < 1 or self.batch < 2:
            raise ValueError(
                "generator/repulsor_diffusion: fit_epoch >= 0, placement_steps >= 0, iterations >= 1, batch >= 2"
            )
        if self.lr <= 0 or self.placement_lr <= 0 or not 0 <= self.held_out < 0.5:
            raise ValueError("generator/repulsor_diffusion: positive learning rates, 0 <= held_out < 0.5")
        return self


class IdentityDiffusionParamsSchema(_StrictModel):
    identity: Literal["diffusion", "coordinate", "gaussian"] = "diffusion"
    recordings: Literal["diffusion", "distribution", "residual"] = "diffusion"
    borrow_gradient: StrictBoolVal = True
    denoise_recordings: StrictBoolVal = False
    joint: StrictBoolVal = True
    weight: StrictFloatVal = 1.0
    start_epoch: StrictIntVal = 16
    refresh_every: StrictIntVal = 5
    bank_size: StrictIntVal = 1000
    max_draws: StrictIntVal = 20
    classes_per_batch: StrictIntVal = 50
    neg_classes_per_batch: StrictIntVal = 0
    mutual_crowding: Literal["real_high", "none"] = "real_high"
    samples_per_class: StrictIntVal = 2
    nearest_band: tuple[StrictFloatVal, StrictFloatVal] = (0.05, 0.95)
    identity_batch: StrictIntVal = 512
    subspace_dim: StrictIntVal = 0
    subspace_residual: Literal["isotropic", "anisotropic"] = "isotropic"
    active_var_cutoff: StrictFloatVal = 1.0
    spectrum_alpha: StrictFloatVal = 1.0
    residual_base: Literal["classifier_weight", "ema_mean"] = "classifier_weight"
    ema_momentum: StrictFloatVal = 0.9
    use_identity_offset: StrictBoolVal = True
    transport_mode: Literal["riemannian", "euclidean"] = "riemannian"
    steps: StrictIntVal = 100
    hidden: StrictIntVal = 512
    seed: StrictIntVal = 42

    @model_validator(mode="after")
    def _check(self) -> IdentityDiffusionParamsSchema:
        where = "generator/identity_diffusion: "
        if not self.borrow_gradient and self.recordings != "residual":
            raise ValueError(where + "borrow_gradient: false only applies to recordings: residual")
        if self.residual_base == "ema_mean" and self.recordings != "residual":
            raise ValueError(where + "residual_base: ema_mean only applies to recordings: residual")
        if not 0.0 <= self.ema_momentum < 1.0:
            raise ValueError(where + "ema_momentum must lie in [0, 1)")
        if not self.use_identity_offset and self.recordings != "residual":
            raise ValueError(where + "use_identity_offset: false only applies to recordings: residual")
        if self.transport_mode == "euclidean" and self.recordings != "residual":
            raise ValueError(where + "transport_mode: euclidean only applies to recordings: residual")
        if self.subspace_dim < 0:
            raise ValueError(where + "subspace_dim must be >= 0")
        if self.subspace_dim > 0 and self.identity == "coordinate":
            raise ValueError(where + "subspace_dim > 0 cannot be combined with identity: coordinate")
        if not 0.0 < self.active_var_cutoff <= 1.0:
            raise ValueError(where + "active_var_cutoff must lie in (0, 1]")
        if not 0.0 < self.spectrum_alpha <= 2.0:
            raise ValueError(where + "spectrum_alpha must lie in (0, 2]")
        if (self.active_var_cutoff < 1.0 or self.spectrum_alpha != 1.0) and self.subspace_dim <= 0:
            raise ValueError(where + "active_var_cutoff < 1.0 or spectrum_alpha != 1.0 requires subspace_dim > 0")
        if self.neg_classes_per_batch < 0:
            raise ValueError(where + "neg_classes_per_batch must be >= 0")
        if self.denoise_recordings and self.recordings == "diffusion":
            raise ValueError(where + "denoise_recordings is redundant with recordings: diffusion")
        if self.denoise_recordings and self.weight == 0:
            raise ValueError(where + "denoise_recordings needs weight > 0")
        if self.weight < 0 or self.start_epoch < 0 or self.refresh_every < 0:
            raise ValueError(where + "weight, start_epoch and refresh_every must be >= 0")
        if min(self.bank_size, self.classes_per_batch) < 2 or min(
            self.max_draws, self.samples_per_class, self.identity_batch, self.hidden
        ) < 1:
            raise ValueError(where + "bank_size and classes_per_batch >= 2; other sizes >= 1")
        if self.steps < 2 or not 0 <= self.nearest_band[0] < self.nearest_band[1] <= 1:
            raise ValueError(where + "steps >= 2 and 0 <= nearest_band[0] < nearest_band[1] <= 1")
        return self


# --- critic ---
class HubertMixupParamsSchema(_StrictModel):
    hubert_model_name: StrictStrVal = "facebook/hubert-large-ls960-ft"
    freeze_hubert: StrictBoolVal = False
    lr: StrictFloatVal = 2e-4
    betas: tuple[StrictFloatVal, StrictFloatVal] = (0.5, 0.999)
    schedule: Literal["paired", "source_state_machine"] = "paired"
    pretrain_epochs: StrictIntVal = 15
    pretrain_g_steps: StrictIntVal = 5
    reduction: Literal["sum", "mean"] = "sum"
    lambda_mode: Literal["dynamic", "fixed"] = "dynamic"
    lambda_init: StrictFloatVal = 0.25
    lambda_floor: StrictFloatVal = 1e-4
    lambda_cap: StrictFloatVal = 0.01
    lambda_fixed: StrictFloatVal = 0.05
    lambda_pretrain: StrictFloatVal = 5e-4

    @model_validator(mode="after")
    def _check(self) -> HubertMixupParamsSchema:
        if self.lr <= 0 or self.pretrain_g_steps < 1 or self.lambda_floor > self.lambda_cap:
            raise ValueError("critic/hubert_mixup_d: lr > 0, pretrain_g_steps >= 1, lambda_floor <= lambda_cap")
        return self


class ReDimNetSpaceParamsSchema(_StrictModel):
    teacher: dict[str, Any] = Field(default_factory=dict)
    hidden: StrictIntVal = 512
    bridge_weight: StrictFloatVal = 1.0
    lr: StrictFloatVal = 2e-4
    betas: tuple[StrictFloatVal, StrictFloatVal] = (0.5, 0.999)
    schedule: Literal["paired", "source_state_machine"] = "paired"
    pretrain_epochs: StrictIntVal = 15
    pretrain_g_steps: StrictIntVal = 5
    reduction: Literal["sum", "mean"] = "sum"
    lambda_mode: Literal["dynamic", "fixed"] = "dynamic"
    lambda_init: StrictFloatVal = 0.25
    lambda_floor: StrictFloatVal = 1e-4
    lambda_cap: StrictFloatVal = 0.01
    lambda_fixed: StrictFloatVal = 0.05
    lambda_pretrain: StrictFloatVal = 5e-4

    @model_validator(mode="after")
    def _check(self) -> ReDimNetSpaceParamsSchema:
        where = "critic/redimnet_space: "
        if self.lr <= 0 or self.pretrain_g_steps < 1 or self.lambda_floor > self.lambda_cap:
            raise ValueError(where + "lr > 0, pretrain_g_steps >= 1, lambda_floor <= lambda_cap")
        if self.hidden < 1 or self.bridge_weight <= 0:
            raise ValueError(where + "hidden >= 1 and bridge_weight > 0")
        if {"mode", "output_head"} & set(self.teacher):
            raise ValueError(where + "the teacher is always frozen and has no output head")
        return self


class ProjectionMLPParamsSchema(_StrictModel):
    hidden: StrictIntVal = 256
    dropout: StrictFloatVal = 0.1
    lr: StrictFloatVal = 2e-3
    betas: tuple[StrictFloatVal, StrictFloatVal] = (0.5, 0.999)
    schedule: Literal["paired", "source_state_machine"] = "paired"
    pretrain_epochs: StrictIntVal = 15
    pretrain_g_steps: StrictIntVal = 5
    reduction: Literal["sum", "mean"] = "mean"
    g_mode: Literal["fake_only", "paired"] = "fake_only"
    lambda_mode: Literal["dynamic", "fixed"] = "dynamic"
    lambda_init: StrictFloatVal = 0.05
    lambda_floor: StrictFloatVal = 1e-4
    lambda_cap: StrictFloatVal = 0.05
    lambda_fixed: StrictFloatVal = 0.02
    lambda_pretrain: StrictFloatVal = 5e-4
    init_logit_scale: StrictFloatVal = 4.0

    @model_validator(mode="after")
    def _check(self) -> ProjectionMLPParamsSchema:
        where = "critic/projection_mlp_d: "
        if self.hidden < 16 or not 0.0 <= self.dropout < 0.9:
            raise ValueError(where + "hidden >= 16 and 0 <= dropout < 0.9")
        if self.lr <= 0 or self.lambda_floor > self.lambda_cap or self.init_logit_scale <= 0:
            raise ValueError(where + "lr > 0, lambda_floor <= lambda_cap, init_logit_scale > 0")
        return self


# --- structure ---
class PaCMAPParamsSchema(_StrictModel):
    variant: Literal["pacmap", "repulsor"] = "pacmap"
    weight: StrictFloatVal = 1.0
    space: Literal["map", "embedding"] = "map"
    map_dim: StrictIntVal = 2
    map_hidden: StrictIntVal = 256
    train_encoder: StrictBoolVal = True
    scale: StrictFloatVal = 1.0
    neighbour_source: Literal["bank", "batch"] = "bank"
    bank_per_speaker: StrictIntVal = 4
    neighbours: StrictIntVal = 3
    mid_near: StrictIntVal = 2
    further: StrictIntVal = 6
    phase_epochs: tuple[StrictIntVal, StrictIntVal] = (10, 20)
    seed: StrictIntVal = 0

    @model_validator(mode="after")
    def _check(self) -> PaCMAPParamsSchema:
        if self.space == "map" and min(self.map_dim, self.map_hidden) < 1:
            raise ValueError("structure/pacmap: map_dim and map_hidden >= 1")
        if not self.train_encoder and self.space != "map":
            raise ValueError("structure/pacmap: train_encoder: false needs space: map (nothing else would train)")
        if self.weight < 0 or self.scale <= 0 or min(self.neighbours, self.mid_near, self.further) < 0:
            raise ValueError("structure/pacmap: weight >= 0, scale > 0, pair counts >= 0")
        if self.neighbour_source == "bank" and self.bank_per_speaker < 1:
            raise ValueError("structure/pacmap: bank_per_speaker >= 1 with neighbour_source: bank")
        if not 0 <= self.phase_epochs[0] <= self.phase_epochs[1]:
            raise ValueError("structure/pacmap: phase_epochs = [p1, p2] with 0 <= p1 <= p2")
        return self


class CenterLossParamsSchema(_StrictModel):
    weight: StrictFloatVal = 0.1
    start_epoch: StrictIntVal = 16
    ema_momentum: StrictFloatVal = 0.9

    @model_validator(mode="after")
    def _check(self) -> CenterLossParamsSchema:
        if self.weight < 0 or self.start_epoch < 0 or not 0.0 <= self.ema_momentum < 1.0:
            raise ValueError("structure/center_loss: weight >= 0, start_epoch >= 0, 0 <= ema_momentum < 1")
        return self


# ----------------------------------------------------------------------------------- discriminated slot unions
class _SlotEntry(_StrictModel):
    @model_validator(mode="before")
    @classmethod
    def _accept_type_alias(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"name": value, "params": {}}
        if isinstance(value, dict) and "type" in value and "name" not in value:
            copied = dict(value)
            copied["name"] = copied.pop("type")
            return copied
        return value


class ManifestAudioSlot(_SlotEntry):
    name: Literal["manifest_audio"] = "manifest_audio"
    params: ManifestAudioParamsSchema = Field(default_factory=ManifestAudioParamsSchema)


class FbankSlot(_SlotEntry):
    name: Literal["fbank"] = "fbank"
    params: FbankParamsSchema = Field(default_factory=FbankParamsSchema)


class WaveformSlot(_SlotEntry):
    name: Literal["waveform"] = "waveform"
    params: EmptyParamsSchema = Field(default_factory=EmptyParamsSchema)


class MFAConformerSlot(_SlotEntry):
    name: Literal["mfa_conformer"] = "mfa_conformer"
    params: MFAConformerParamsSchema = Field(default_factory=MFAConformerParamsSchema)


class EcapaSlot(_SlotEntry):
    name: Literal["ecapa_tdnn"] = "ecapa_tdnn"
    params: EcapaParamsSchema = Field(default_factory=EcapaParamsSchema)


class ReDimNet2Slot(_SlotEntry):
    name: Literal["redimnet2"] = "redimnet2"
    params: ReDimNet2ParamsSchema = Field(default_factory=ReDimNet2ParamsSchema)


class AMSoftmaxSlot(_SlotEntry):
    name: Literal["am_softmax"] = "am_softmax"
    params: AMSoftmaxParamsSchema = Field(default_factory=AMSoftmaxParamsSchema)


class NoGeneratorSlot(_SlotEntry):
    name: Literal["none"] = "none"
    params: EmptyParamsSchema = Field(default_factory=EmptyParamsSchema)


class MidpointGeneratorSlot(_SlotEntry):
    name: Literal["midpoint"] = "midpoint"
    params: EmptyParamsSchema = Field(default_factory=EmptyParamsSchema)


class DistributionGeneratorSlot(_SlotEntry):
    name: Literal["distribution"] = "distribution"
    params: DistributionParamsSchema = Field(default_factory=DistributionParamsSchema)


class CRPGeneratorSlot(_SlotEntry):
    name: Literal["crp"] = "crp"
    params: CRPParamsSchema = Field(default_factory=CRPParamsSchema)


class RepulsorDiffusionSlot(_SlotEntry):
    name: Literal["repulsor_diffusion"] = "repulsor_diffusion"
    params: RepulsorDiffusionParamsSchema = Field(default_factory=RepulsorDiffusionParamsSchema)


class SessionShiftDiffusionParamsSchema(_StrictModel):
    layer_idx: StrictIntVal = 2
    mode: Literal["cfm", "gaussian", "real_bank"] = "cfm"
    fit_epoch: StrictIntVal = 16
    refit_every_epochs: StrictIntVal = 4
    hidden: StrictIntVal = 512
    cfm_steps: StrictIntVal = 1500
    cfm_batch: StrictIntVal = 1024
    cfm_lr: StrictFloatVal = 1.0e-3
    sample_steps: StrictIntVal = 8
    shift_scale: StrictFloatVal = 1.0
    ramp_epochs: StrictIntVal = 2
    ramp_start_scale: StrictFloatVal = 0.2
    apply_prob: StrictFloatVal = 1.0
    max_norm_std: StrictFloatVal = 3.0
    invariance_weight: StrictFloatVal = 0.1
    min_videos_per_speaker: StrictIntVal = 2
    max_pairs_per_speaker: StrictIntVal = 64
    real_bank_size: StrictIntVal = 4096
    virtual_speakers: StrictBoolVal = False
    sessions_per_virtual: StrictIntVal = 2
    slerp_range: tuple[StrictFloatVal, StrictFloatVal] = (0.3, 0.7)
    cross_session_proto: StrictBoolVal = False
    disjoint_halves: StrictBoolVal = False
    channel_mask_ratio: StrictFloatVal = 0.0
    time_mask_ratio: StrictFloatVal = 0.0
    asymmetric_crop: StrictBoolVal = False
    short_crop_range: tuple[StrictFloatVal, StrictFloatVal] = (0.35, 0.50)
    hard_pair_topk: StrictIntVal = 0
    affine_film: StrictBoolVal = False
    log_std_clamp: StrictFloatVal = 0.7
    crp_mode: Literal["batch", "persistent_uniform", "persistent_crp", "persistent_powered_crp"] = "batch"
    crp_alpha: StrictFloatVal = 1.0
    crp_beta: StrictFloatVal = 1.0
    crp_topk: StrictIntVal = 4
    crp_max_factor: StrictIntVal = 4
    crp_max_identities: Union[StrictIntVal, None] = None
    crp_creation_mass_policy: Literal["popularity", "count"] = "popularity"
    crp_fixed_bank: StrictBoolVal = False
    crp_bank_size: StrictIntVal = 4
    persistent_proto_mode: Literal["none", "ema_proto"] = "none"
    persistent_proto_alpha: StrictFloatVal = 0.5
    persistent_proto_ema: StrictFloatVal = 0.9
    persistent_negatives: StrictBoolVal = True
    fresh_parent_paths: StrictBoolVal = False
    fresh_history_size: StrictIntVal = 4
    seed: StrictIntVal = 42

    @model_validator(mode="after")
    def _check(self) -> SessionShiftDiffusionParamsSchema:
        where = "generator/session_shift_diffusion: "
        if self.layer_idx < 0 or self.fit_epoch < 0 or self.refit_every_epochs < 0:
            raise ValueError(where + "layer_idx, fit_epoch and refit_every_epochs must be >= 0")
        if self.hidden < 16 or self.cfm_steps < 1 or self.cfm_batch < 4 or self.cfm_lr <= 0:
            raise ValueError(where + "invalid CFM training hyperparameters")
        if self.sample_steps < 1 or self.shift_scale < 0 or self.ramp_epochs < 0:
            raise ValueError(where + "invalid sampling hyperparameters")
        if not 0.0 <= self.ramp_start_scale <= 1.0:
            raise ValueError(where + "ramp_start_scale must lie in [0, 1]")
        if not 0.0 < self.apply_prob <= 1.0:
            raise ValueError(where + "apply_prob must lie in (0, 1]")
        if self.max_norm_std <= 0 or self.invariance_weight < 0:
            raise ValueError(where + "max_norm_std > 0 and invariance_weight >= 0")
        if self.min_videos_per_speaker < 2 or self.max_pairs_per_speaker < 1 or self.real_bank_size < 16:
            raise ValueError(where + "invalid pair/bank parameters")
        if self.sessions_per_virtual < 2:
            raise ValueError(where + "sessions_per_virtual must be >= 2")
        if not 0.0 < self.slerp_range[0] <= self.slerp_range[1] < 1.0:
            raise ValueError(where + "slerp_range must satisfy 0 < low <= high < 1")
        if not 0.0 <= self.channel_mask_ratio < 0.8 or not 0.0 <= self.time_mask_ratio < 0.8:
            raise ValueError(where + "channel_mask_ratio and time_mask_ratio must lie in [0, 0.8)")
        if not 0.0 < self.short_crop_range[0] <= self.short_crop_range[1] <= 1.0:
            raise ValueError(where + "short_crop_range must satisfy 0 < low <= high <= 1")
        if self.hard_pair_topk < 0:
            raise ValueError(where + "hard_pair_topk must be >= 0")
        if not 0.0 < self.log_std_clamp <= 2.0:
            raise ValueError(where + "log_std_clamp must lie in (0, 2.0]")
        if self.crp_alpha <= 0 or not 0.0 <= self.crp_beta <= 1.0:
            raise ValueError(where + "crp_alpha must be > 0 and crp_beta must lie in [0, 1]")
        if self.crp_topk < 1 or self.crp_max_factor < 1 or self.crp_bank_size < 1:
            raise ValueError(where + "crp_topk, crp_max_factor, crp_bank_size must be >= 1")
        if self.crp_max_identities is not None and self.crp_max_identities < 1:
            raise ValueError(where + "crp_max_identities must be >= 1 when provided")
        if not 0.0 <= self.persistent_proto_alpha <= 1.0:
            raise ValueError(where + "persistent_proto_alpha must lie in [0, 1]")
        if not 0.0 <= self.persistent_proto_ema < 1.0:
            raise ValueError(where + "persistent_proto_ema must lie in [0, 1)")
        if self.fresh_history_size < 1:
            raise ValueError(where + "fresh_history_size must be >= 1")
        return self


class IdentityDiffusionSlot(_SlotEntry):
    name: Literal["identity_diffusion"] = "identity_diffusion"
    params: IdentityDiffusionParamsSchema = Field(default_factory=IdentityDiffusionParamsSchema)


class SyntheticClusterFlowParamsSchema(_StrictModel):
    fit_epoch: StrictIntVal = 16
    refit_every_epochs: StrictIntVal = 5
    bank_size: StrictIntVal = 2000
    max_draws: StrictIntVal = 25
    classes_per_batch: StrictIntVal = 25
    neg_classes_per_batch: StrictIntVal = 0
    sessions_per_class: StrictIntVal = 2
    subspace_dim: StrictIntVal = 32
    subspace_residual: Literal["isotropic", "anisotropic"] = "anisotropic"
    active_var_cutoff: StrictFloatVal = 0.99
    spectrum_alpha: StrictFloatVal = 0.7
    nearest_band: tuple[StrictFloatVal, StrictFloatVal] = (0.05, 0.95)
    mutual_crowding: Literal["real_high", "none"] = "real_high"
    session_mode: Literal["cfm", "gaussian", "real_bank"] = "cfm"
    hidden: StrictIntVal = 384
    cfm_steps: StrictIntVal = 1200
    cfm_batch: StrictIntVal = 1024
    cfm_lr: StrictFloatVal = 1.0e-3
    sample_steps: StrictIntVal = 8
    session_scale: StrictFloatVal = 1.0
    within_scale: StrictFloatVal = 0.7
    max_angle_rad: StrictFloatVal = 1.25
    borrow_gradient: StrictBoolVal = True
    min_videos_per_speaker: StrictIntVal = 2
    real_bank_size: StrictIntVal = 4096
    seed: StrictIntVal = 42

    @model_validator(mode="after")
    def _check(self) -> SyntheticClusterFlowParamsSchema:
        where = "generator/synthetic_cluster_flow: "
        if self.fit_epoch < 0 or self.refit_every_epochs < 0:
            raise ValueError(where + "fit_epoch and refit_every_epochs must be >= 0")
        if self.bank_size < 4 or self.max_draws < 1 or self.classes_per_batch < 2 or self.sessions_per_class < 1:
            raise ValueError(where + "invalid bank/batch/session sizes")
        if self.neg_classes_per_batch < 0 or self.subspace_dim < 1:
            raise ValueError(where + "neg_classes_per_batch >= 0 and subspace_dim >= 1")
        if not 0.0 < self.active_var_cutoff <= 1.0 or not 0.0 < self.spectrum_alpha <= 2.0:
            raise ValueError(where + "invalid active_var_cutoff or spectrum_alpha")
        if not 0.0 <= self.nearest_band[0] < self.nearest_band[1] <= 1.0:
            raise ValueError(where + "nearest_band must satisfy 0 <= low < high <= 1")
        if self.hidden < 16 or self.cfm_steps < 1 or self.cfm_batch < 4 or self.cfm_lr <= 0:
            raise ValueError(where + "invalid CFM hyperparameters")
        if self.sample_steps < 1 or self.session_scale < 0 or self.within_scale < 0 or self.max_angle_rad <= 0:
            raise ValueError(where + "invalid sampling scales")
        if self.min_videos_per_speaker < 2 or self.real_bank_size < 16:
            raise ValueError(where + "min_videos_per_speaker >= 2 and real_bank_size >= 16")
        return self


class SessionShiftDiffusionSlot(_SlotEntry):
    name: Literal["session_shift_diffusion"] = "session_shift_diffusion"
    params: SessionShiftDiffusionParamsSchema = Field(default_factory=SessionShiftDiffusionParamsSchema)


class SyntheticClusterFlowSlot(_SlotEntry):
    name: Literal["synthetic_cluster_flow"] = "synthetic_cluster_flow"
    params: SyntheticClusterFlowParamsSchema = Field(default_factory=SyntheticClusterFlowParamsSchema)


class NoCriticSlot(_SlotEntry):
    name: Literal["none"] = "none"
    params: EmptyParamsSchema = Field(default_factory=EmptyParamsSchema)


class HubertMixupSlot(_SlotEntry):
    name: Literal["hubert_mixup_d"] = "hubert_mixup_d"
    params: HubertMixupParamsSchema = Field(default_factory=HubertMixupParamsSchema)


class ReDimNetSpaceSlot(_SlotEntry):
    name: Literal["redimnet_space"] = "redimnet_space"
    params: ReDimNetSpaceParamsSchema = Field(default_factory=ReDimNetSpaceParamsSchema)


class ProjectionMLPSlot(_SlotEntry):
    name: Literal["projection_mlp_d"] = "projection_mlp_d"
    params: ProjectionMLPParamsSchema = Field(default_factory=ProjectionMLPParamsSchema)


class NoStructureSlot(_SlotEntry):
    name: Literal["none"] = "none"
    params: EmptyParamsSchema = Field(default_factory=EmptyParamsSchema)


class PaCMAPSlot(_SlotEntry):
    name: Literal["pacmap"] = "pacmap"
    params: PaCMAPParamsSchema = Field(default_factory=PaCMAPParamsSchema)


class CenterLossSlot(_SlotEntry):
    name: Literal["center_loss"] = "center_loss"
    params: CenterLossParamsSchema = Field(default_factory=CenterLossParamsSchema)


DatasetSlotSpec = Annotated[Union[ManifestAudioSlot], Field(discriminator="name")]
FeaturesSlotSpec = Annotated[Union[FbankSlot, WaveformSlot], Field(discriminator="name")]
EncoderSlotSpec = Annotated[Union[MFAConformerSlot, EcapaSlot, ReDimNet2Slot], Field(discriminator="name")]
LossSlotSpec = Annotated[Union[AMSoftmaxSlot], Field(discriminator="name")]
GeneratorSlotSpec = Annotated[
    Union[
        NoGeneratorSlot,
        MidpointGeneratorSlot,
        DistributionGeneratorSlot,
        CRPGeneratorSlot,
        RepulsorDiffusionSlot,
        IdentityDiffusionSlot,
        SessionShiftDiffusionSlot,
        SyntheticClusterFlowSlot,
    ],
    Field(discriminator="name"),
]
CriticSlotSpec = Annotated[
    Union[NoCriticSlot, HubertMixupSlot, ReDimNetSpaceSlot, ProjectionMLPSlot], Field(discriminator="name")
]
StructureSlotSpec = Annotated[Union[NoStructureSlot, PaCMAPSlot, CenterLossSlot], Field(discriminator="name")]


SLOT_ADAPTERS: dict[str, TypeAdapter[Any]] = {
    "dataset": TypeAdapter(DatasetSlotSpec),
    "features": TypeAdapter(FeaturesSlotSpec),
    "encoder": TypeAdapter(EncoderSlotSpec),
    "loss": TypeAdapter(LossSlotSpec),
    "generator": TypeAdapter(GeneratorSlotSpec),
    "critic": TypeAdapter(CriticSlotSpec),
    "structure": TypeAdapter(StructureSlotSpec),
}

KNOWN_COMPONENTS: dict[str, tuple[str, ...]] = {
    "dataset": ("manifest_audio",),
    "features": ("fbank", "waveform"),
    "encoder": ("ecapa_tdnn", "mfa_conformer", "redimnet2"),
    "loss": ("am_softmax",),
    "generator": (
        "crp",
        "distribution",
        "identity_diffusion",
        "midpoint",
        "none",
        "repulsor_diffusion",
        "session_shift_diffusion",
        "synthetic_cluster_flow",
    ),
    "critic": ("hubert_mixup_d", "none", "projection_mlp_d", "redimnet_space"),
    "structure": ("center_loss", "none", "pacmap"),
}

# Cross-field compatibility: each built-in encoder declares the feature representation it consumes.
ENCODER_EXPECTED_FEATURES: dict[str, str] = {
    "mfa_conformer": "fbank",
    "ecapa_tdnn": "fbank",
    "redimnet2": "waveform",
}


def format_validation_error(err: ValidationError, context: str = "") -> str:
    """Turn Pydantic v2 errors into concise, actionable messages preserving CAARMA error tokens."""
    parts: list[str] = []
    extra_keys: list[str] = []
    for item in err.errors():
        loc = ".".join(str(p) for p in item.get("loc", ()) if p != "__root__")
        err_type = item.get("type", "")
        msg = item.get("msg", "")
        if err_type == "extra_forbidden":
            extra_keys.append(loc.split(".")[-1] if loc else str(item.get("input", "")))
        elif err_type == "union_tag_invalid":
            parts.append(msg)
        else:
            prefix = f"{context}.{loc}" if (context and loc) else (loc or context)
            parts.append(f"{prefix}: {msg}" if prefix else msg)
    if extra_keys:
        label = "unknown params" if "/" in context else "unknown keys"
        prefix = f"{context}: " if context else ""
        parts.insert(0, f"{prefix}{label} {sorted(extra_keys)}")
    return "; ".join(parts) or str(err)


def validate_component_spec(slot: str, name: str, params: dict[str, Any] | None) -> BaseModel:
    """Validate a built-in component entry through its Pydantic v2 discriminated union (torch-free)."""
    if slot not in SLOT_ADAPTERS:
        raise ConfigError(f"Unknown slot {slot!r}; slots are {', '.join(SLOT_ADAPTERS)}")
    if name not in KNOWN_COMPONENTS[slot]:
        raise ConfigError(f"Unknown {slot} {name!r}; registered: {', '.join(KNOWN_COMPONENTS[slot])}")
    try:
        return SLOT_ADAPTERS[slot].validate_python({"name": name, "params": dict(params or {})})
    except ValidationError as err:
        raise ConfigError(format_validation_error(err, f"{slot}/{name}")) from err


# ----------------------------------------------------------------------------------- full JSON Schema export
class DataSchema(_StrictModel):
    train_manifest: StrictStrVal
    trial_path: StrictStrVal
    eval_root: StrictStrVal
    model_cache_dir: StrictStrVal = ""
    num_speakers: Union[StrictIntVal, Literal["auto"]] = "auto"
    batch_size: StrictIntVal = 50
    num_workers: StrictIntVal = 4


class SyntheticLossSchema(_StrictModel):
    weight: Union[StrictFloatVal, Literal["inverse_num_speakers"]] = "inverse_num_speakers"
    shared_softmax: StrictBoolVal = False
    shared_start_epoch: StrictIntVal = 0
    decoupled_real_softmax: StrictBoolVal = False

    @model_validator(mode="after")
    def _check(self) -> SyntheticLossSchema:
        if self.decoupled_real_softmax and not self.shared_softmax:
            raise ValueError("synthetic.decoupled_real_softmax requires synthetic.shared_softmax: true")
        return self


class OptimSchema(_StrictModel):
    lr: StrictFloatVal = 2e-3
    weight_decay: StrictFloatVal = 1e-7
    warmup_steps: StrictIntVal = 2000
    decay_after_epoch: StrictIntVal | None = 16
    step_size_epochs: StrictIntVal | None = None
    decay_gamma: StrictFloatVal = 0.5
    cosine_start_epoch: StrictIntVal | None = None
    min_lr: StrictFloatVal | None = None
    epochs: StrictIntVal = 30

    @model_validator(mode="after")
    def _check(self) -> OptimSchema:
        if self.step_size_epochs is not None and self.step_size_epochs < 1:
            raise ValueError("optim.step_size_epochs must be >= 1")
        if self.step_size_epochs is not None and self.decay_after_epoch is not None:
            raise ValueError("optim: set either step_size_epochs (StepLR) or decay_after_epoch (single decay), not both")
        if self.cosine_start_epoch is not None and (self.cosine_start_epoch < 0 or self.cosine_start_epoch >= self.epochs):
            raise ValueError("optim.cosine_start_epoch must lie in [0, epochs)")
        if self.min_lr is not None and (self.min_lr < 0 or self.min_lr > self.lr):
            raise ValueError("optim.min_lr must lie in [0, lr]")
        return self


class ComputeSchema(_StrictModel):
    devices: StrictIntVal = 4
    num_nodes: StrictIntVal = 1
    precision: Literal["32", "32-true", "16-mixed", "bf16-mixed"] = "16-mixed"
    seed: StrictIntVal = 42
    sync_batchnorm: StrictBoolVal = False


class OutputSchema(_StrictModel):
    run_root: StrictStrVal
    title: StrictStrVal = ""
    save_top_k: StrictIntVal = 3
    use_wandb: StrictBoolVal = False
    rerun_tag: StrictStrVal = ""


class ExperimentSchema(_StrictModel):
    """Full typed JSON Schema view of a CAARMA experiment with discriminated unions for every slot."""

    name: StrictStrVal
    data: DataSchema
    output: OutputSchema
    features: FeaturesSlotSpec
    encoder: EncoderSlotSpec
    loss: LossSlotSpec
    dataset: DatasetSlotSpec = Field(default_factory=ManifestAudioSlot)
    generator: GeneratorSlotSpec = Field(default_factory=NoGeneratorSlot)
    critic: CriticSlotSpec = Field(default_factory=NoCriticSlot)
    structure: StructureSlotSpec = Field(default_factory=NoStructureSlot)
    synthetic: SyntheticLossSchema = Field(default_factory=SyntheticLossSchema)
    optim: OptimSchema = Field(default_factory=OptimSchema)
    compute: ComputeSchema = Field(default_factory=ComputeSchema)
    init_checkpoint: StrictStrVal | None = None
    resume_checkpoint: StrictStrVal | None = None
    resume_mode: Literal["exact", "branch"] = "exact"
    notes: StrictStrVal = ""

    @model_validator(mode="after")
    def _check_cross_slot_compatibility(self) -> ExperimentSchema:
        expected_features = ENCODER_EXPECTED_FEATURES.get(self.encoder.name)
        if expected_features is not None and self.features.name != expected_features:
            raise ValueError(
                f"encoder/{self.encoder.name} requires features/{expected_features}, got features/{self.features.name}"
            )
        return self


def export_json_schema() -> dict[str, Any]:
    """Export the full JSON Schema (with all 7 discriminated component unions) for YAML validation / IDE support."""
    return ExperimentSchema.model_json_schema()
