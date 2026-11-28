"""Typed experiment config: load, compose, validate, hash.

An experiment YAML may name a ``base`` file (path relative to itself) and override any part of it.
Dicts merge recursively; a component entry whose ``name`` changes replaces its ``params`` wholesale.
Unknown keys and wrong types are errors. ``run_hash`` is the sha256 of the resolved scientific config
(fields marked ``hash=False`` - paths, titles, logging - are left out), so one config = one run identity.

Torch-free unless ``validate_components=True`` (which imports the registered components).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import re
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

from caarma.registry import SLOTS, ConfigError, check_type


def _meta(hash_: bool = True, doc: str = "") -> Dict[str, Any]:
    return {"hash": hash_, "doc": doc}


@dataclass(frozen=True)
class Component:
    name: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DataConfig:
    train_manifest: str = field(metadata=_meta(False, "CSV with utt_paths, utt_spk_int_labels"))
    trial_path: str = field(metadata=_meta(False))
    eval_root: str = field(metadata=_meta(False))
    num_speakers: Union[int, str] = "auto"   # "auto" = count labels in the manifest
    crop_seconds: float = 3.0
    sample_rate: int = 16000
    batch_size: int = 50                     # per device
    num_workers: int = field(default=4, metadata=_meta(False))
    model_cache_dir: str = field(default="", metadata=_meta(False, "cache for pretrained models (HuBERT, ReDimNet)"))
    augment: Dict[str, bool] = field(default_factory=lambda: {
        "add_noise": False, "add_reverb": False, "drop_freq": False, "drop_chunk": False})

    def check(self) -> None:
        if self.num_speakers != "auto" and (not isinstance(self.num_speakers, int) or self.num_speakers < 2):
            raise ConfigError("data.num_speakers must be 'auto' or an integer >= 2")
        allowed = {"add_noise", "add_reverb", "drop_freq", "drop_chunk"}
        if set(self.augment) - allowed:
            raise ConfigError(f"data.augment: unknown keys {sorted(set(self.augment) - allowed)}")
        if self.crop_seconds <= 0 or self.batch_size < 2:
            raise ConfigError("data.crop_seconds must be > 0 and data.batch_size >= 2")


@dataclass(frozen=True)
class SyntheticLossConfig:
    weight: Union[float, str] = "inverse_num_speakers"   # CAARMA: 1 / num_speakers
    shared_softmax: bool = False                         # True: synthetic classes join the real softmax

    def check(self) -> None:
        if isinstance(self.weight, str) and self.weight != "inverse_num_speakers":
            raise ConfigError("synthetic.weight must be a number or 'inverse_num_speakers'")
        if not isinstance(self.weight, str) and self.weight < 0:
            raise ConfigError("synthetic.weight must be non-negative")


@dataclass(frozen=True)
class OptimConfig:
    lr: float = 2e-3
    weight_decay: float = 1e-7
    warmup_steps: int = 2000
    decay_after_epoch: Optional[int] = 16
    decay_gamma: float = 0.5
    epochs: int = 30

    def check(self) -> None:
        if self.lr <= 0 or self.weight_decay < 0 or self.warmup_steps < 0 or self.epochs < 1:
            raise ConfigError("optim: lr > 0, weight_decay >= 0, warmup_steps >= 0, epochs >= 1")
        if not 0 < self.decay_gamma <= 1:
            raise ConfigError("optim.decay_gamma must be in (0, 1]")


@dataclass(frozen=True)
class ComputeConfig:
    devices: int = 4
    num_nodes: int = 1
    precision: str = "16-mixed"
    seed: int = 42
    sync_batchnorm: bool = False

    def check(self) -> None:
        if self.precision not in {"32", "32-true", "16-mixed", "bf16-mixed"}:
            raise ConfigError(f"compute.precision {self.precision!r} not supported")


@dataclass(frozen=True)
class OutputConfig:
    run_root: str = field(metadata=_meta(False))
    title: str = field(default="", metadata=_meta(False))
    save_top_k: int = field(default=3, metadata=_meta(False))
    use_wandb: bool = field(default=False, metadata=_meta(False))
    rerun_tag: str = ""   # set to run a config whose hash already has a result


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = field(metadata=_meta(False))
    data: DataConfig
    output: OutputConfig
    features: Component
    encoder: Component
    loss: Component
    generator: Component = Component("none")
    critic: Component = Component("none")
    structure: Component = Component("none")
    synthetic: SyntheticLossConfig = SyntheticLossConfig()
    optim: OptimConfig = OptimConfig()
    compute: ComputeConfig = ComputeConfig()
    init_checkpoint: Optional[str] = field(default=None, metadata=_meta(False))
    notes: str = field(default="", metadata=_meta(False))


# ----------------------------------------------------------------------------------- loading
_ENV = re.compile(r"\$\{[^}]+\}")


def _expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, str):
        out = os.path.expanduser(os.path.expandvars(value))
        if _ENV.search(out):
            raise ConfigError(f"Unresolved environment variable in {value!r}")
        return out
    return value


def _merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in over.items():
        old = out.get(key)
        if key in SLOTS and isinstance(value, dict) and isinstance(old, dict) \
                and value.get("name", old.get("name")) != old.get("name"):
            out[key] = copy.deepcopy(value)               # a different implementation: start clean
        elif isinstance(value, dict) and isinstance(old, dict):
            out[key] = _merge(old, value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read(path: Path, seen: tuple = ()) -> Dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ConfigError(f"Circular base chain: {' -> '.join(map(str, seen + (path,)))}")
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    base = raw.pop("base", None)
    if base is None:
        return raw
    return _merge(_read((path.parent / base), seen + (path,)), raw)


def _build(cls: type, data: Any, where: str):
    if cls is Component:
        if isinstance(data, str):
            data = {"name": data}
        if not isinstance(data, dict) or "name" not in data:
            raise ConfigError(f"{where}: expected {{name: ..., params: {{...}}}}")
        unknown = set(data) - {"name", "params"}
        if unknown:
            raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
        params = data.get("params") or {}
        if not isinstance(params, dict):
            raise ConfigError(f"{where}.params: expected a mapping")
        return Component(str(data["name"]), dict(params))
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping")
    hints = typing.get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ConfigError(f"{where or 'config'}: unknown keys {unknown}; allowed {sorted(fields)}")
    kwargs = {}
    for name, f in fields.items():
        key = f"{where}.{name}" if where else name
        if name not in data:
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                raise ConfigError(f"{key}: required")
            continue
        hint = hints[name]
        if dataclasses.is_dataclass(hint):
            kwargs[name] = _build(hint, data[name], key)
        else:
            check_type(data[name], hint, key)
            kwargs[name] = data[name]
    instance = cls(**kwargs)
    if hasattr(instance, "check"):
        instance.check()
    return instance


def load_config(path: Union[str, Path], validate_components: bool = False) -> ExperimentConfig:
    """Read an experiment YAML (with its base chain), expand ${ENV} values and validate everything."""
    data = _expand_env(_read(Path(path)))
    config = _build(ExperimentConfig, data, "")
    if validate_components:
        import caarma.components  # noqa: F401  (registers the implementations)
        from caarma.registry import make_params
        for slot in SLOTS:
            spec: Component = getattr(config, slot)
            make_params(slot, spec.name, spec.params)
    return config


# ----------------------------------------------------------------------------------- identity
def to_dict(config: ExperimentConfig, scientific_only: bool = False) -> Dict[str, Any]:
    def walk(obj: Any) -> Any:
        if dataclasses.is_dataclass(obj):
            out = {}
            for f in dataclasses.fields(obj):
                if scientific_only and not f.metadata.get("hash", True):
                    continue
                out[f.name] = walk(getattr(obj, f.name))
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
