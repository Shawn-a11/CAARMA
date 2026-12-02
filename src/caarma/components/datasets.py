"""dataset slot: how audio is read, cropped and batched.

``manifest_audio`` keeps the exact behaviour of functions/dataset.py + functions/loader.py (the 3.11 runs): a CSV
manifest with ``utt_paths`` and contiguous ``utt_spk_int_labels``, a random ``crop_seconds`` crop per item (reflect
pad when shorter), shuffled batches, full-length evaluation utterances. Formats are whatever torchaudio decodes
(WAV for Vox1, M4A for Vox2 needs the ffmpeg backend); ``check_decoding`` decodes real files of every format in the
manifest through this dataset, so a missing backend fails before training instead of mid-epoch.
"""

from __future__ import annotations

import collections
import os
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from caarma.registry import ConfigError, register


@dataclass(frozen=True)
class ManifestAudioParams:
    crop_seconds: float = 3.0
    sample_rate: int = 16000
    shuffle: bool = True
    eval_workers: int = 10

    def check(self) -> None:
        if self.crop_seconds <= 0 or self.sample_rate <= 0:
            raise ConfigError("dataset/manifest_audio: crop_seconds and sample_rate must be positive")


@register("dataset", "manifest_audio")
class ManifestAudio:
    Params = ManifestAudioParams

    def __init__(self, params: ManifestAudioParams, **_):
        self.p = params

    # ---------------------------------------------------------------- training / evaluation
    def train_dataset(self, data):
        from functions.dataset import Train_Dataset
        return Train_Dataset(data.train_manifest, self.p.crop_seconds, do_augmentation=False, augmentation=None)  # type: ignore[arg-type]

    def datamodule(self, data, seed: int | None = None):
        import random

        from pytorch_lightning import LightningDataModule

        component = self

        class Module(LightningDataModule):
            def train_dataloader(self):
                dataset = component.train_dataset(data)
                epoch = int(getattr(self.trainer, "current_epoch", 0)) if self.trainer is not None else 0
                generator = None
                worker_init = None
                if seed is not None:
                    epoch_seed = int(seed) + epoch * 100_003
                    generator = torch.Generator()
                    generator.manual_seed(epoch_seed)

                    def _seed_worker(worker_id: int, base: int = epoch_seed) -> None:
                        s = (base + worker_id * 1_009) % (2**32)
                        random.seed(s)
                        np.random.seed(s)
                        torch.manual_seed(s)

                    worker_init = _seed_worker

                return DataLoader(
                    dataset,
                    shuffle=component.p.shuffle,
                    num_workers=data.num_workers,
                    batch_size=data.batch_size,
                    pin_memory=True,
                    drop_last=False,
                    generator=generator,
                    worker_init_fn=worker_init,
                )

            def val_dataloader(self):
                from functions.dataset import Evaluation_Dataset
                trials = np.loadtxt(data.trial_path, str)
                paths = np.unique(np.concatenate((trials.T[1], trials.T[2])))
                return DataLoader(Evaluation_Dataset(paths, root=data.eval_root), num_workers=component.p.eval_workers,
                                  shuffle=False, batch_size=1)

            def test_dataloader(self):
                return self.val_dataloader()

        return Module()

    def embedding_loader(self, data, world_size: int, rank: int):
        """Every training utterance once, training crop, no shuffle; for fitting a generator mid-run."""
        dataset = self.train_dataset(data)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        return DataLoader(dataset, sampler=sampler, batch_size=data.batch_size, num_workers=data.num_workers,
                          pin_memory=True)

    # ---------------------------------------------------------------- checks (run on a compute node)
    def check_decoding(self, data, per_format: int = 2) -> dict:
        """Decode ``per_format`` real files of each extension in the manifest through the training dataset."""
        import pandas as pd
        import torchaudio
        frame = pd.read_csv(data.train_manifest, usecols=["utt_paths", "utt_spk_int_labels"])
        by_ext = collections.defaultdict(list)
        for path in frame["utt_paths"].values:
            ext = os.path.splitext(str(path))[1].lower()
            if len(by_ext[ext]) < per_format:
                by_ext[ext].append(str(path))
        dataset = self.train_dataset(data)
        index = {str(p): i for i, p in enumerate(dataset.paths)}
        report = {}
        for ext, paths in sorted(by_ext.items()):
            for path in paths:
                info = torchaudio.info(path)
                if info.sample_rate != self.p.sample_rate:
                    raise RuntimeError(f"{path}: sample rate {info.sample_rate}, expected {self.p.sample_rate}")
                item = dataset[index[path]]
                expected = int(self.p.crop_seconds * info.sample_rate)
                if item["waveform"].shape[-1] != expected or not torch.isfinite(item["waveform"]).all():
                    raise RuntimeError(f"{path}: decoded shape {tuple(item['waveform'].shape)}, expected {expected}")
            report[ext] = {"checked": len(paths), "example": paths[0]}
        labels = sorted(int(v) for v in frame["utt_spk_int_labels"].unique())
        if labels != list(range(len(labels))):
            raise RuntimeError("utt_spk_int_labels must be contiguous from 0")
        report["speakers"], report["utterances"] = len(labels), int(len(frame))
        return report
