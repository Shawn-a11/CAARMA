"""Full CAARMA 3.11 from scratch with only the synthetic-speaker generator replaced (pipeline v3, source track).

The run is train_paper_aligned.py itself: its cli_main, Task, data, model, AM-Softmax, L_syn at weight 1/num_spk,
HuBERT Mixup Discriminator, paired D/G schedule, dynamic lambda_adv, optimiser schedule (lr 2e-3, 2000-update warmup,
x0.5 from epoch index 16), 16-mixed DDP on 4 GPUs, validation with the source AMP scorer and checkpointing are
unchanged. This entry subclasses its Task and, for an arm with a generator (pipeline/arms.py SOURCE_ARMS), binds that
generator in place of helper.mixup_avg.mixup_data_euc_avg inside criterion.amsoftmax_mix_gan, the one place the
source makes synthetic speakers. Before generator_start_epoch (zero-based) the generator returns the source output.

repulsor_diffusion: at the start of epoch index 16 (the first epoch after the 15 GAN-pretraining epochs, and the
learning-rate decay) every training utterance is embedded once (eval mode, 3 s crop, no gradient; all RNG states restored afterwards),
the residuals unit(x) - unit(W_label) with conditions unit(W_label) are gathered from the four ranks, rank 0 fits the
conditional diffusion (2% of utterances held out for a realism record) and broadcasts it, and the generator becomes
active: ParamRepulsor placement of every synthetic speaker plus diffusion samples
(criterion/repulsor_diffusion_generator.py). Logs: SOURCE_RUNTIME_START, GENERATOR_FIT, GENERATOR_STATS per epoch.

  python train_caarma_vox1_3p11_source.py --config config_psc_vox1_3p11_source_<arm>.yaml --devices 4
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import criterion.amsoftmax_mix_gan as gan
import train_paper_aligned as control
from criterion.repulsor_diffusion_generator import ResidualDiffusion, fit_diffusion
from functions.dataset import Train_Dataset
from helper.config_utils import load_experiment_config
from pipeline import arms

BRANCH = "exp/psc/vox1/source-repulsor-diffusion-20261109"
REFERENCE_CONFIG = "config_psc_vox1_paper_aligned.yaml"
ALLOWED_DIFFERENCES = {"save_dir", "title", "generator_arm", "experiment_branch", "method"}
HELD_OUT = 0.02
SOURCE_TASK = control.Task


def validate_config(config, reference):
    """The arm's config is the 3.11 config except the run location, title and the generator fields."""
    arm = config.get("generator_arm")
    if arm not in arms.SOURCE_ARMS:
        raise ValueError(f"Unknown generator arm {arm!r}")
    keys = set(config) | set(reference)
    changed = sorted(k for k in keys if config.get(k) != reference.get(k) and k not in ALLOWED_DIFFERENCES)
    if changed:
        raise ValueError(f"Config differs from {REFERENCE_CONFIG} outside the generator fields: {changed}")
    if config.get("checkpoint_path", "None") != "None":
        raise ValueError("From scratch only: checkpoint_path must be None (the generator state is not resumable)")
    return arm


def realism(real, generated, cond):
    """Held-out real residuals against generated ones for the same conditions."""
    def q(v):
        return [float(x) for x in torch.quantile(v.float(), torch.tensor([0.25, 0.5, 0.75], device=v.device))]
    cos = lambda r: F.cosine_similarity(cond + r, cond, dim=1)
    return {"residual_norm_real": q(real.norm(dim=1)), "residual_norm_generated": q(generated.norm(dim=1)),
            "cos_to_centre_real": q(cos(real)), "cos_to_centre_generated": q(cos(generated)),
            "dim_std_ratio": float((generated.std(0) / real.std(0).clamp(min=1e-8)).mean())}


class Task(SOURCE_TASK):
    def __init__(self, features, model, loss, config, **kwargs):
        super().__init__(features, model, loss, config, **kwargs)
        self.arm = config["generator_arm"]
        spec = arms.SOURCE_ARMS[self.arm]
        # Plain attribute, not a submodule: the generator adds no parameters, DDP and the checkpoint layout stay.
        object.__setattr__(self, "generator", arms.source_generator(self.arm))
        self.start_epoch = int(spec["params"]["start_epoch"]) if spec["params"] else None
        self.diffusion_params = spec["params"]["diffusion"] if spec["params"] else None
        self.generator_dir = Path(config["save_dir"]).parent / "generator"
        if self.generator is not None:
            gan.mixup_data_euc_avg = self.generator  # the only change to the source method

    def on_train_start(self):
        if self.current_epoch != 0 or self.global_step != 0:
            raise RuntimeError("From scratch only")
        print("SOURCE_RUNTIME_START " + json.dumps({
            "rank": self.global_rank, "world_size": self.trainer.world_size, "arm": self.arm,
            "generator": type(self.generator).__name__ if self.generator else "source mixup_data_euc_avg",
            "generator_bound": gan.mixup_data_euc_avg is self.generator if self.generator else
            gan.mixup_data_euc_avg.__module__ == "helper.mixup_avg",
            "start_epoch": self.start_epoch, "batches": self.trainer.num_training_batches}), flush=True)

    def on_train_batch_start(self, batch, batch_idx):
        if self.generator is not None:
            self.generator.seed_batch(self.current_epoch, batch_idx, self.global_rank)

    def on_train_epoch_start(self):
        if self.generator is None:
            return
        if self.current_epoch == self.start_epoch:
            self.fit_generator()
        if self.current_epoch > self.start_epoch and not self.generator.active:
            raise RuntimeError("Generator not active after its start epoch (resumed run?)")
        self.generator.reset_stats()

    def on_train_epoch_end(self):
        if self.generator is not None and self.generator.active and self.trainer.is_global_zero:
            print("GENERATOR_STATS " + json.dumps({"epoch": self.current_epoch, "rank": 0,
                                                   **self.generator.summary()}), flush=True)

    def embed_training_set(self):
        """Every training utterance once, as in training (3 s crop, no augmentation), eval mode, no gradient."""
        world = self.trainer.world_size
        dataset = Train_Dataset(self.config["dataset"], self.config["second"], do_augmentation=False,
                                augmentation=None)
        sampler = DistributedSampler(dataset, num_replicas=world, rank=self.global_rank, shuffle=False)
        loader = DataLoader(dataset, sampler=sampler, batch_size=self.config["batch_size"],
                            num_workers=self.config["num_workers"], pin_memory=True)
        modes = (self.features.training, self.model.training)
        self.features.eval()
        self.model.eval()
        vectors, labels = [], []
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            for batch in loader:
                wave = batch["waveform"].to(self.device, non_blocking=True)
                vectors.append(self.model(self.features(wave)).float())
                labels.append(batch["mapped_id"].to(self.device))
        self.features.train(modes[0])
        self.model.train(modes[1])
        vectors, labels = torch.cat(vectors), torch.cat(labels).long()
        if not torch.isfinite(vectors).all():
            raise RuntimeError("Non-finite training embeddings")
        return vectors, labels, len(dataset)

    def fit_generator(self):
        # Restore every RNG afterwards: the fit (rank 0 only) must not shift the training run's random streams.
        states = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
        try:
            self._fit_generator()
        finally:
            random.setstate(states[0])
            np.random.set_state(states[1])
            torch.set_rng_state(states[2])
            torch.cuda.set_rng_state_all(states[3])

    def _fit_generator(self):
        start = time.time()
        vectors, labels, rows = self.embed_training_set()
        U = F.normalize(self.loss.W.detach().float().t(), dim=1)
        cond = U[labels]
        residual = F.normalize(vectors, dim=1) - cond
        distributed = dist.is_available() and dist.is_initialized()
        if distributed:
            parts = [torch.empty_like(residual) for _ in range(dist.get_world_size())]
            dist.all_gather(parts, residual.contiguous())
            residual = torch.cat(parts)
            parts = [torch.empty_like(cond) for _ in range(dist.get_world_size())]
            dist.all_gather(parts, cond.contiguous())
            cond = torch.cat(parts)
        params = self.diffusion_params
        diffusion = ResidualDiffusion(residual.shape[1], params["hidden"]).to(self.device)
        if self.trainer.is_global_zero:
            order = torch.randperm(len(residual), generator=torch.Generator().manual_seed(params["seed"]))
            held = order[: int(HELD_OUT * len(order))].to(self.device)
            fit = order[int(HELD_OUT * len(order)):].to(self.device)
            diffusion, curve = fit_diffusion(residual[fit], cond[fit], params["iterations"], params["batch"],
                                             params["lr"], params["seed"], params["hidden"])
            generated = diffusion.sample(cond[held], torch.Generator(device=self.device).manual_seed(1),
                                         self.generator.ddim_steps)
            record = {"epoch": self.current_epoch, "training_rows": rows, "gathered_rows": len(residual),
                      "fit_rows": len(fit), "held_out_rows": len(held), "loss_curve": curve,
                      "scale": float(diffusion.scale), "seconds": round(time.time() - start, 1),
                      "realism": realism(residual[held], generated, cond[held])}
            print("GENERATOR_FIT " + json.dumps(record), flush=True)
            self.generator_dir.mkdir(parents=True, exist_ok=True)
            torch.save(diffusion.state_dict(), self.generator_dir / f"diffusion_epoch{self.current_epoch:02d}.pt")
            (self.generator_dir / f"fit_epoch{self.current_epoch:02d}.json").write_text(json.dumps(record) + "\n")
        if distributed:
            for tensor in diffusion.state_dict().values():
                dist.broadcast(tensor, 0)
        diffusion.eval().requires_grad_(False)
        if not all(torch.isfinite(t).all() for t in diffusion.state_dict().values()):
            raise RuntimeError("Non-finite diffusion weights")
        self.generator.activate(diffusion)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["method"] = {"entry": "train_caarma_vox1_3p11_source.py", "branch": BRANCH, "arm": self.arm,
                                "generator": arms.SOURCE_ARMS[self.arm]}
        if self.generator is not None and self.generator.diffusion is not None:
            checkpoint["generator_diffusion"] = {k: v.cpu() for k, v in self.generator.diffusion.state_dict().items()}


def main():
    import sys

    args = sys.argv[1:]
    config_path = args[args.index("--config") + 1]
    root = Path(__file__).resolve().parent
    validate_config(load_experiment_config(config_path), load_experiment_config(str(root / REFERENCE_CONFIG)))
    control.Task = Task  # the source cli_main builds this Task; nothing else in it changes
    control.cli_main()


if __name__ == "__main__":
    main()
