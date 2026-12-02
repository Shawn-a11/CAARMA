"""Structural composition interfaces (typing.Protocol) for every swappable CAARMA slot.

Components are joined by composition rather than inheritance: any Python object or ``torch.nn.Module``
implementing a slot's protocol can be registered and wired into ``CaarmaTask`` without subclassing
a CAARMA base class. Pyright verifies protocol conformance statically, and ``@runtime_checkable``
enables runtime checks in tests and registration hooks.

This module is intentionally torch-free so static type checking, config validation, and CPU-only CI
never require PyTorch.
"""

from __future__ import annotations

from typing import Any, Literal, Protocol, runtime_checkable

SlotName = Literal[
    "dataset",
    "features",
    "encoder",
    "loss",
    "generator",
    "critic",
    "structure",
]


@runtime_checkable
class SyntheticBatchProtocol(Protocol):
    """Output of a synthetic generator for one training batch."""

    embeddings: Any
    labels: Any
    class_weights: Any


@runtime_checkable
class DatasetProtocol(Protocol):
    """Slot ``dataset``: builds the training/validation data module from ``DataConfig``."""

    def datamodule(self, data_cfg: Any) -> Any: ...


@runtime_checkable
class FeatureExtractorProtocol(Protocol):
    """Slot ``features``: waveform ``(B, T)`` -> encoder input."""

    def __call__(self, waveform: Any) -> Any: ...


@runtime_checkable
class SpeakerEncoderProtocol(Protocol):
    """Slot ``encoder``: features -> speaker embedding ``(B, embedding_dim)``."""

    embedding_dim: int

    def __call__(self, features: Any) -> Any: ...


@runtime_checkable
class SpeakerLossProtocol(Protocol):
    """Slot ``loss``: classification loss over real, synthetic, and shared real+synthetic speaker classes."""

    W: Any

    def real(self, embeddings: Any, labels: Any) -> tuple[Any, Any]: ...

    def synthetic(self, batch: SyntheticBatchProtocol) -> tuple[Any, Any]: ...

    def shared(self, embeddings: Any, labels: Any, batch: SyntheticBatchProtocol) -> tuple[Any, Any, Any]: ...


@runtime_checkable
class SyntheticGeneratorProtocol(Protocol):
    """Slot ``generator``: produces synthetic speaker embeddings, labels, and class prototypes."""

    fit_epoch: int | None
    needs_shared_softmax: bool

    def generate(self, embeddings: Any, labels: Any, class_weights: Any) -> SyntheticBatchProtocol | None: ...


@runtime_checkable
class RealismCriticProtocol(Protocol):
    """Slot ``critic``: judges realism of synthetic embeddings against real embeddings."""

    active: bool

    def updates(self, epoch: int, batch_idx: int) -> tuple[str, ...]: ...

    def d_loss(self, real: Any, fake: Any) -> Any: ...

    def g_loss(self, real: Any, fake: Any) -> Any: ...

    def adversarial_weight(self, epoch: int, real_loss: Any, g_loss: Any) -> float: ...


@runtime_checkable
class StructureLossProtocol(Protocol):
    """Slot ``structure``: auxiliary geometric regularizer on speaker embeddings."""

    def __call__(self, embeddings: Any, labels: Any) -> Any: ...

    def stats(self) -> dict[str, Any] | None: ...


SLOT_PROTOCOLS: dict[str, type] = {
    "dataset": DatasetProtocol,
    "features": FeatureExtractorProtocol,
    "encoder": SpeakerEncoderProtocol,
    "loss": SpeakerLossProtocol,
    "generator": SyntheticGeneratorProtocol,
    "critic": RealismCriticProtocol,
    "structure": StructureLossProtocol,
}
