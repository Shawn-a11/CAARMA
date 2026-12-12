"""Typed experiment config: OmegaConf composition + Pydantic v2 validation + SHA-256 run_hash identity.

An experiment YAML may name a ``base`` file (path relative to itself), use OmegaConf ``${...}``
cross-field interpolation and ``${oc.env:VAR}`` (as well as legacy ``${VAR}``), and receive CLI
dotlist overrides (e.g. ``optim.lr=1e-3``). Dicts merge recursively; a component entry whose
``name`` (or ``type`` alias) changes replaces its ``params`` wholesale.

Pydantic v2 enforces ``extra="forbid"``, strict scalar types, range constraints, cross-field rules,
and discriminated unions for every component slot (torch-free). ``run_hash`` is the SHA-256 of the
canonical JSON of the resolved scientific config (fields with ``hash=False`` — paths, titles,
logging — are excluded), preserving exact experiment deduplication across refactors.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from caarma.registry import SLOTS, ConfigError
from caarma.schemas import (
    ENCODER_EXPECTED_FEATURES,
    KNOWN_COMPONENTS,
    StrictBoolVal,
    StrictFloatVal,
    StrictIntVal,
    StrictStrVal,
    export_json_schema,
    format_validation_error,
    validate_component_spec,
)


def _no_hash(doc: str = "") -> dict[str, Any]:
    extra: dict[str, Any] = {"hash": False}
    if doc:
        extra["doc"] = doc
    return extra


class _StrictConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Component(_StrictConfigModel):
    name: StrictStrVal
    params: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"name": value, "params": {}}
        if isinstance(value, dict):
            copied = dict(value)
            if "type" in copied and "name" not in copied:
                copied["name"] = copied.pop("type")
            if copied.get("params") is None:
                copied["params"] = {}
            elif not isinstance(copied["params"], dict):
                raise ValueError("params: expected a mapping")
            return copied
        return value


class DataConfig(_StrictConfigModel):
    """Where the data is (paths are not part of the run hash). How it is loaded is the `dataset` component."""

    train_manifest: StrictStrVal = Field(json_schema_extra=_no_hash("CSV with utt_paths, utt_spk_int_labels"))
    trial_path: StrictStrVal = Field(json_schema_extra=_no_hash())
    eval_root: StrictStrVal = Field(json_schema_extra=_no_hash())
    model_cache_dir: StrictStrVal = Field(
        default="",
        json_schema_extra=_no_hash("cache for pretrained models (HuBERT, ReDimNet)"),
    )
    num_speakers: Union[StrictIntVal, StrictStrVal] = "auto"  # "auto" = count labels in the manifest
    batch_size: StrictIntVal = 50  # per device
    num_workers: StrictIntVal = Field(default=4, json_schema_extra=_no_hash())

    @model_validator(mode="after")
    def _check(self) -> DataConfig:
        if self.num_speakers != "auto" and (not isinstance(self.num_speakers, int) or self.num_speakers < 2):
            raise ValueError("data.num_speakers must be 'auto' or an integer >= 2")
        if self.batch_size < 2:
            raise ValueError("data.batch_size must be >= 2")
        return self


class SyntheticLossConfig(_StrictConfigModel):
    weight: Union[StrictFloatVal, StrictStrVal] = "inverse_num_speakers"  # CAARMA: 1 / num_speakers
    shared_softmax: StrictBoolVal = False  # True: one softmax over real + synthetic classes
    shared_start_epoch: StrictIntVal = 0  # synthetic classes join the shared softmax from this epoch
    decoupled_real_softmax: StrictBoolVal = Field(
        default=False,
        json_schema_extra={"omit_if_false": True},
    )  # True: real samples use real-only denominator; synthetic samples use shared [real | virtual] denominator

    @model_validator(mode="after")
    def _check(self) -> SyntheticLossConfig:
        if isinstance(self.weight, str) and self.weight != "inverse_num_speakers":
            raise ValueError("synthetic.weight must be a number or 'inverse_num_speakers'")
        if not isinstance(self.weight, str) and self.weight < 0:
            raise ValueError("synthetic.weight must be non-negative")
        if self.shared_start_epoch < 0:
            raise ValueError("synthetic.shared_start_epoch must be >= 0")
        if self.decoupled_real_softmax and not self.shared_softmax:
            raise ValueError("synthetic.decoupled_real_softmax requires synthetic.shared_softmax: true")
        return self


class OptimConfig(_StrictConfigModel):
    lr: StrictFloatVal = 2e-3
    weight_decay: StrictFloatVal = 1e-7
    warmup_steps: StrictIntVal = 2000
    decay_after_epoch: Optional[StrictIntVal] = 16
    step_size_epochs: Optional[StrictIntVal] = Field(default=None, json_schema_extra={"omit_if_none": True})
    decay_gamma: StrictFloatVal = 0.5
    cosine_start_epoch: Optional[StrictIntVal] = Field(default=None, json_schema_extra={"omit_if_none": True})
    min_lr: Optional[StrictFloatVal] = Field(default=None, json_schema_extra={"omit_if_none": True})
    epochs: StrictIntVal = 30
    val_every_n_epochs: StrictIntVal = Field(default=1, json_schema_extra=_no_hash())
    val_dense_from_epoch: Optional[StrictIntVal] = Field(default=None, json_schema_extra=_no_hash())
    stop_after_epoch: Optional[StrictIntVal] = Field(default=None, json_schema_extra=_no_hash())

    @model_validator(mode="after")
    def _check(self) -> OptimConfig:
        if self.lr <= 0 or self.weight_decay < 0 or self.warmup_steps < 0 or self.epochs < 1:
            raise ValueError("optim: lr > 0, weight_decay >= 0, warmup_steps >= 0, epochs >= 1")
        if not 0 < self.decay_gamma <= 1:
            raise ValueError("optim.decay_gamma must be in (0, 1]")
        if self.step_size_epochs is not None and self.step_size_epochs < 1:
            raise ValueError("optim.step_size_epochs must be >= 1")
        if self.step_size_epochs is not None and self.decay_after_epoch is not None:
            raise ValueError("optim: set either step_size_epochs (StepLR) or decay_after_epoch (single decay), not both")
        if self.cosine_start_epoch is not None and (self.cosine_start_epoch < 0 or self.cosine_start_epoch >= self.epochs):
            raise ValueError("optim.cosine_start_epoch must lie in [0, epochs)")
        if self.min_lr is not None and (self.min_lr < 0 or self.min_lr > self.lr):
            raise ValueError("optim.min_lr must lie in [0, lr]")
        if self.val_every_n_epochs < 1:
            raise ValueError("optim.val_every_n_epochs must be >= 1")
        if self.val_dense_from_epoch is not None and self.val_dense_from_epoch < 0:
            raise ValueError("optim.val_dense_from_epoch must be >= 0")
        if self.stop_after_epoch is not None and self.stop_after_epoch < 0:
            raise ValueError("optim.stop_after_epoch must be >= 0")
        return self


class ComputeConfig(_StrictConfigModel):
    devices: StrictIntVal = 4
    num_nodes: StrictIntVal = 1
    precision: StrictStrVal = "16-mixed"
    seed: StrictIntVal = 42
    sync_batchnorm: StrictBoolVal = False

    @model_validator(mode="after")
    def _check(self) -> ComputeConfig:
        if self.precision not in {"32", "32-true", "16-mixed", "bf16-mixed"}:
            raise ValueError(f"compute.precision {self.precision!r} not supported")
        return self


class OutputConfig(_StrictConfigModel):
    run_root: StrictStrVal = Field(json_schema_extra=_no_hash())
    title: StrictStrVal = Field(default="", json_schema_extra=_no_hash())
    save_top_k: StrictIntVal = Field(default=3, json_schema_extra=_no_hash())
    use_wandb: StrictBoolVal = Field(default=False, json_schema_extra=_no_hash())
    rerun_tag: StrictStrVal = ""  # set to run a config whose hash already has a result


class ExperimentConfig(_StrictConfigModel):
    name: StrictStrVal = Field(json_schema_extra=_no_hash())
    data: DataConfig
    output: OutputConfig
    features: Component
    encoder: Component
    loss: Component
    dataset: Component = Field(default_factory=lambda: Component(name="manifest_audio"))
    generator: Component = Field(default_factory=lambda: Component(name="none"))
    critic: Component = Field(default_factory=lambda: Component(name="none"))
    structure: Component = Field(default_factory=lambda: Component(name="none"))
    synthetic: SyntheticLossConfig = Field(default_factory=SyntheticLossConfig)
    optim: OptimConfig = Field(default_factory=OptimConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    init_checkpoint: Optional[StrictStrVal] = Field(default=None, json_schema_extra=_no_hash())
    resume_checkpoint: Optional[StrictStrVal] = Field(default=None, json_schema_extra=_no_hash())
    resume_mode: Literal["exact", "branch"] = Field(default="exact", json_schema_extra=_no_hash())
    notes: StrictStrVal = Field(default="", json_schema_extra=_no_hash())

    @model_validator(mode="after")
    def _check_cross_slot_compatibility(self) -> ExperimentConfig:
        expected_features = ENCODER_EXPECTED_FEATURES.get(self.encoder.name)
        if expected_features is not None and self.features.name != expected_features:
            raise ValueError(
                f"encoder/{self.encoder.name} requires features/{expected_features}, got features/{self.features.name}"
            )
        return self


# ----------------------------------------------------------------------------------- OmegaConf composition
_LEGACY_ENV = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")
_OC_ENV = re.compile(r"\$\{oc\.env:([^,}]+)(,[^}]*)?\}")


def _slot_impl_name(entry: Any) -> Optional[str]:
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        raw = entry.get("name", entry.get("type"))
        return str(raw) if raw is not None else None
    return None


def _normalize_slot_dict(entry: Any) -> Any:
    if isinstance(entry, str):
        return {"name": entry}
    if isinstance(entry, dict) and "type" in entry and "name" not in entry:
        copied = copy.deepcopy(entry)
        copied["name"] = copied.pop("type")
        return copied
    return copy.deepcopy(entry)


def _merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in over.items():
        old = out.get(key)
        if key in SLOTS:
            norm_old = _normalize_slot_dict(old) if old is not None else None
            norm_val = _normalize_slot_dict(value)
            old_name = _slot_impl_name(norm_old)
            new_name = _slot_impl_name(norm_val)
            if isinstance(norm_old, dict) and isinstance(norm_val, dict):
                if new_name is not None and old_name is not None and new_name != old_name:
                    out[key] = norm_val  # a different implementation: start clean
                else:
                    out[key] = _merge(norm_old, norm_val)
            else:
                out[key] = norm_val
        elif isinstance(value, dict) and isinstance(old, dict):
            out[key] = _merge(old, value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path, seen: tuple[Path, ...] = ()) -> Dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ConfigError(f"Circular base chain: {' -> '.join(map(str, seen + (path,)))}")
    try:
        loaded = OmegaConf.load(path)
    except (OmegaConfBaseException, OSError) as err:
        raise ConfigError(f"{path}: failed to load YAML: {err}") from err
    raw = OmegaConf.to_container(loaded, resolve=False)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    raw_dict: Dict[str, Any] = {str(k): v for k, v in raw.items()}
    base = raw_dict.pop("base", None)
    if base is None:
        return raw_dict
    if not isinstance(base, str):
        raise ConfigError(f"{path}: 'base' must be a relative file path string")
    return _merge(_read_yaml(path.parent / base, seen + (path,)), raw_dict)


def _rewrite_env_interpolations(value: Any, top_keys: set[str]) -> Any:
    """Validate required env vars and normalize legacy ``${VAR}`` into OmegaConf ``${oc.env:VAR}``."""
    if isinstance(value, dict):
        return {k: _rewrite_env_interpolations(v, top_keys) for k, v in value.items()}
    if isinstance(value, list):
        return [_rewrite_env_interpolations(v, top_keys) for v in value]
    if isinstance(value, str):
        for match in _OC_ENV.finditer(value):
            var_name, default_part = match.group(1).strip(), match.group(2)
            if default_part is None and var_name not in os.environ:
                raise ConfigError(f"Unresolved environment variable {var_name!r} in {value!r}")

        def _replace_legacy(match: re.Match[str]) -> str:
            var_name = match.group(1)
            if var_name in top_keys:
                return match.group(0)
            if var_name not in os.environ:
                raise ConfigError(f"Unresolved environment variable in {value!r}")
            return f"${{oc.env:{var_name}}}"

        return _LEGACY_ENV.sub(_replace_legacy, value)
    return value


def _expand_user_paths(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _expand_user_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_user_paths(v) for v in value]
    if isinstance(value, str) and value.startswith("~"):
        return os.path.expanduser(value)
    return value


def load_config(
    path: Union[str, Path],
    validate_components: bool = False,
    overrides: Sequence[str] = (),
) -> ExperimentConfig:
    """Read an experiment YAML (with its ``base`` chain), apply OmegaConf interpolation & dotlist
    overrides, and validate with Pydantic v2.

    When ``validate_components=True``, every component slot is validated against its Pydantic v2
    discriminated union (torch-free) and — when ``caarma.components`` is importable — against the
    runtime registry as well.
    """
    raw = _read_yaml(Path(path))
    if overrides:
        try:
            dot_cfg = OmegaConf.from_dotlist(list(overrides))
            dot_dict = OmegaConf.to_container(dot_cfg, resolve=False)
        except OmegaConfBaseException as err:
            raise ConfigError(f"Invalid CLI override: {err}") from err
        if not isinstance(dot_dict, dict):
            raise ConfigError("CLI overrides must form a key=value mapping")
        raw = _merge(raw, {str(k): v for k, v in dot_dict.items()})

    rewritten = _rewrite_env_interpolations(raw, set(raw))
    try:
        oc_cfg = OmegaConf.create(rewritten)
        resolved = OmegaConf.to_container(oc_cfg, resolve=True)
    except OmegaConfBaseException as err:
        raise ConfigError(f"Unresolved interpolation in config: {err}") from err
    if not isinstance(resolved, dict):
        raise ConfigError(f"{path}: resolved config must be a mapping")
    data = _expand_user_paths(resolved)

    try:
        config = ExperimentConfig.model_validate(data)
    except ValidationError as err:
        raise ConfigError(format_validation_error(err)) from err

    if validate_components:
        _validate_all_components(config)
    return config


def _validate_all_components(config: ExperimentConfig) -> None:
    runtime_ready = False
    try:
        import caarma.components  # noqa: F401  (registers the implementations)

        runtime_ready = True
    except ImportError:
        runtime_ready = False

    if runtime_ready:
        from caarma.registry import make_params

        for slot in SLOTS:
            spec: Component = getattr(config, slot)
            if spec.name in KNOWN_COMPONENTS.get(slot, ()):
                validate_component_spec(slot, spec.name, spec.params)
            make_params(slot, spec.name, spec.params)
    else:
        for slot in SLOTS:
            spec = getattr(config, slot)
            validate_component_spec(slot, spec.name, spec.params)


# ----------------------------------------------------------------------------------- identity & schema
_OMIT_DEFAULT_COMPONENT_PARAMS: dict[str, dict[str, Any]] = {
    "identity_diffusion": {
        "spectrum_alpha": 1.0,
        "active_var_cutoff": 1.0,
        "subspace_residual": "isotropic",
    },
    "session_shift_diffusion": {
        "crp_mode": "batch",
        "crp_alpha": 1.0,
        "crp_beta": 1.0,
        "crp_topk": 4,
        "crp_max_factor": 4,
        "crp_max_identities": None,
        "crp_creation_mass_policy": "popularity",
        "crp_fixed_bank": False,
        "crp_bank_size": 4,
        "persistent_proto_mode": "none",
        "persistent_proto_alpha": 0.5,
        "persistent_proto_ema": 0.9,
        "persistent_negatives": True,
        "fresh_parent_paths": False,
        "fresh_history_size": 4,
    },
}


def to_dict(config: ExperimentConfig, scientific_only: bool = False) -> Dict[str, Any]:
    """Serialize an ``ExperimentConfig`` to plain Python dicts/lists.

    With ``scientific_only=True``, omits fields marked ``hash=False`` so ``run_hash`` depends only
    on the scientific experiment definition.
    """

    def walk(obj: Any) -> Any:
        if isinstance(obj, BaseModel):
            out: Dict[str, Any] = {}
            for name, info in type(obj).model_fields.items():
                extra = info.json_schema_extra if isinstance(info.json_schema_extra, dict) else {}
                if scientific_only and not extra.get("hash", True):
                    continue
                val = getattr(obj, name)
                if scientific_only and extra.get("omit_if_none") and val is None:
                    continue
                if scientific_only and extra.get("omit_if_false") and val is False:
                    continue
                out[name] = walk(val)
            if scientific_only and isinstance(obj, Component) and obj.name in _OMIT_DEFAULT_COMPONENT_PARAMS:
                defaults = _OMIT_DEFAULT_COMPONENT_PARAMS[obj.name]
                params = out.get("params")
                if isinstance(params, dict):
                    out["params"] = {
                        k: v for k, v in params.items() if k not in defaults or v != defaults[k]
                    }
            return out
        if isinstance(obj, dict):
            return {k: walk(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [walk(v) for v in obj]
        return obj

    return walk(config)


def run_hash(config: ExperimentConfig) -> str:
    """sha256 of the canonical JSON of the scientific config (key order and paths do not matter)."""
    canonical = json.dumps(to_dict(config, scientific_only=True), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def run_id(config: ExperimentConfig) -> str:
    return f"{config.name}-{run_hash(config)[:8]}"


def optimizer_learning_rate(
    base_lr,
    update_step,
    warmup_steps,
    current_epoch,
    decay_after_epoch,
    decay_gamma,
    step_size_epochs=None,
    cosine_start_epoch=None,
    min_lr=None,
    total_epochs=None,
):
    """Pre-update LR: linear warm-up by update count, plus StepLR, single-milestone decay, or Ep-tail cosine annealing."""
    warmup = min(1.0, float(update_step + 1) / float(max(1, warmup_steps))) if warmup_steps else 1.0
    if cosine_start_epoch is not None and int(current_epoch) >= int(cosine_start_epoch):
        start_mult = float(decay_gamma) if (
            decay_after_epoch is not None and int(current_epoch) >= int(decay_after_epoch)
        ) else 1.0
        start_lr = float(base_lr) * start_mult
        target_min = 1.0e-5 if min_lr is None else float(min_lr)
        last_epoch = max(int(total_epochs or 30) - 1, int(cosine_start_epoch) + 1)
        span = max(last_epoch - int(cosine_start_epoch), 1)
        progress = min(1.0, max(0.0, float(int(current_epoch) - int(cosine_start_epoch)) / float(span)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(target_min + (start_lr - target_min) * cosine) * warmup
    if step_size_epochs is not None:
        decay = float(decay_gamma) ** (int(current_epoch) // int(step_size_epochs))
    elif decay_after_epoch is not None and int(current_epoch) >= int(decay_after_epoch):
        decay = float(decay_gamma)
    else:
        decay = 1.0
    return float(base_lr) * warmup * decay


__all__ = [
    "Component",
    "ComputeConfig",
    "ConfigError",
    "DataConfig",
    "ExperimentConfig",
    "OptimConfig",
    "OutputConfig",
    "SyntheticLossConfig",
    "export_json_schema",
    "load_config",
    "optimizer_learning_rate",
    "run_hash",
    "run_id",
    "to_dict",
]
