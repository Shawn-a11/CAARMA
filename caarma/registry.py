"""Registry of swappable components.

Every part of the model sits in a named slot. An implementation registers itself under a slot and a
name, declares its parameters as a dataclass, and is built from a config entry
``{name: <registered name>, params: {...}}``. Adding a method means adding one registered class;
the trainer never changes.

    @register("generator", "midpoint")
    class MidpointGenerator(SyntheticGenerator):
        Params = MidpointParams
"""

from __future__ import annotations

import dataclasses
import typing
from typing import Any, Callable, Dict, Type

SLOTS = ("dataset", "features", "encoder", "loss", "generator", "critic", "structure")

_REGISTRY: Dict[str, Dict[str, type]] = {slot: {} for slot in SLOTS}


class ConfigError(ValueError):
    """A config that cannot be run as written."""


def check_type(value: Any, hint: Any, where: str) -> None:
    """Strict YAML-value type check against a type hint (bool is not a number; lists stand for tuples)."""
    origin = typing.get_origin(hint)
    if hint is Any:
        return
    if origin is typing.Union:
        for option in typing.get_args(hint):
            try:
                check_type(value, option, where)
                return
            except ConfigError:
                pass
        raise ConfigError(f"{where}: {value!r} matches none of {typing.get_args(hint)}")
    if hint is type(None):
        if value is not None:
            raise ConfigError(f"{where}: expected null")
        return
    if origin in (dict, Dict):
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {type(value).__name__}")
        args = typing.get_args(hint)
        for k, v in value.items():
            check_type(v, args[1] if args else Any, f"{where}.{k}")
        return
    if origin in (tuple, list):
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}: expected a list, got {type(value).__name__}")
        args = [a for a in typing.get_args(hint) if a is not Ellipsis]
        if origin is tuple and args and len(args) == len(typing.get_args(hint)) and len(value) != len(args):
            raise ConfigError(f"{where}: expected {len(args)} values, got {len(value)}")
        for i, v in enumerate(value):
            check_type(v, args[min(i, len(args) - 1)] if args else Any, f"{where}[{i}]")
        return
    if hint is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return
    if hint is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        return
    if isinstance(hint, type) and not isinstance(value, hint):
        raise ConfigError(f"{where}: expected {hint.__name__}, got {type(value).__name__} {value!r}")


def register(slot: str, name: str) -> Callable[[type], type]:
    if slot not in _REGISTRY:
        raise ConfigError(f"Unknown slot {slot!r}; slots are {', '.join(SLOTS)}")

    def decorator(cls: type) -> type:
        if name in _REGISTRY[slot]:
            raise ConfigError(f"{slot}/{name} is registered twice")
        if not dataclasses.is_dataclass(getattr(cls, "Params", None)):
            raise ConfigError(f"{cls.__name__} needs a dataclass attribute Params")
        cls.slot, cls.registered_name = slot, name
        _REGISTRY[slot][name] = cls
        return cls

    return decorator


def names(slot: str) -> list[str]:
    return sorted(_REGISTRY[slot])


def lookup(slot: str, name: str) -> type:
    if slot not in _REGISTRY:
        raise ConfigError(f"Unknown slot {slot!r}; slots are {', '.join(SLOTS)}")
    if name not in _REGISTRY[slot]:
        raise ConfigError(f"Unknown {slot} {name!r}; registered: {', '.join(names(slot)) or 'none'}")
    return _REGISTRY[slot][name]


def make_params(slot: str, name: str, params: Dict[str, Any] | None):
    """Validate ``params`` against the implementation's Params dataclass (unknown keys rejected)."""
    cls = lookup(slot, name)
    fields = {f.name: f for f in dataclasses.fields(cls.Params)}
    given = dict(params or {})
    unknown = sorted(set(given) - set(fields))
    if unknown:
        raise ConfigError(f"{slot}/{name}: unknown params {unknown}; allowed {sorted(fields)}")
    missing = [n for n, f in fields.items() if n not in given
               and f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
    if missing:
        raise ConfigError(f"{slot}/{name}: missing params {missing}")
    hints = typing.get_type_hints(cls.Params)
    for key, value in given.items():
        check_type(value, hints[key], f"{slot}/{name}.params.{key}")
    instance = cls.Params(**given)
    check = getattr(instance, "check", None)
    if callable(check):
        check()
    return instance


def build(slot: str, name: str, params: Dict[str, Any] | None, **context: Any):
    """Build a registered component; ``context`` carries run-level facts (num_speakers, embedding_dim, ...)."""
    cls: Type = lookup(slot, name)
    return cls(make_params(slot, name, params), **context)
