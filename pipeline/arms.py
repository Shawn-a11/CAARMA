"""Slot registry: the one place where synthetic-speaker arms are defined (contract: pipeline/README.md).

A new experiment adds or edits an entry here, plus at most its own synthetic module (criterion/), identity data
(data/), config and launcher. Everything listed in pipeline/core_manifest.json stays byte-identical; the two entries
(train_caarma_vox1_3p11_placed_ft.py, train_caarma_vox1_3p11_live_identity.py) read their arms from this file.

Every synthetic loss must: take (x, label) and return (loss, samples); see x only through unit(x) (scale-invariant,
like the source AM-Softmax, so it cannot grow embedding norms); build its constants on the input's device; and run in
float32. tests/test_pipeline_contract.py and the Kaggle GPU rehearsal (tools/gpu_rehearsal.py) check all four.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_WEIGHT = 0.5

_MIDPOINT = ("data/placed_identities_20261105/identities_midpoint.npz",
             "c208485dd9a98911b993d268c82dd9d492109529a6cff884d2cc1b7ce9ba8dc0")
_PLACED = ("data/placed_identities_20261105/identities_placed.npz",
           "9145b673e96c966711d880d9d2d7813a7f36181f35ee8dafe2759d023d0722a2")

# Continued training from the 3.11 checkpoint (train_caarma_vox1_3p11_placed_ft.py).
FT_ARMS = {
    "none": {"identity_file": None, "loss": None, "params": None, "identities": None},
    "midpoint": {"identity_file": _MIDPOINT, "loss": "fixed", "params": None, "identities": "unit(c_a + c_b)"},
    "placed": {"identity_file": _PLACED, "loss": "fixed", "params": None,
               "identities": "ParamRepulsor map v2, profile of an unseen speaker"},
    # Same identities as placed; samples rotated, widened and leaned towards neighbours on unit(x)
    # (tools/shaped_cluster_generator.py in the main checkout: chosen on 20 Vox1-O speakers, PASS on the other 20).
    "placed_shaped": {"identity_file": _PLACED, "loss": "shaped", "params": {"gamma": 1.12, "sigma": 0.05, "beta": 0.25},
                      "identities": "ParamRepulsor map v2 (placed arm's identities), shaped clusters: "
                                    "rotate, spread 1.12, unequal widths 0.05, toward neighbours 0.25"},
}

# From scratch with identities rebuilt each epoch from the live centres (train_caarma_vox1_3p11_live_identity.py).
LIVE_ARMS = {
    "none": {"identities": None, "description": None},
    "midpoint": {"identities": "midpoint", "description": "unit(c_j + c_b) of the live centres"},
    "placed": {"identities": "placed", "description": "placed in 192-d against the live centres (option A, no map)"},
}


# Full CAARMA from scratch (train_caarma_vox1_3p11_source.py over the unchanged train_paper_aligned.py): the source
# L_syn (weight 1/num_spk), HuBERT-D and lambda schedule stay; an arm replaces only the synthetic-speaker generator
# (helper.mixup_avg.mixup_data_euc_avg) from generator_start_epoch on. "mixup" is the source generator itself.
SOURCE_ARMS = {
    "mixup": {"generator": None, "params": None,
              "description": "source CAARMA: pair = nearest in-batch speaker by W, sample 0.5 (x_a + x_b)"},
    "repulsor_diffusion": {
        "generator": "repulsor_diffusion",
        "params": {"steps": 100, "lr": 0.01, "ddim_steps": 20, "start_epoch": 16,
                   "diffusion": {"iterations": 4000, "batch": 2048, "lr": 0.001, "hidden": 512, "seed": 42}},
        "description": "4 Nov meeting + ParamRepulsor (NeurIPS 2024): from the source pair's midpoint direction, "
                       "placed by the ParamRepulsor final-phase loss (parents NN, 20 FP, 5 hard-negative MN); "
                       "samples = position + residual from a conditional diffusion fitted on the run's own "
                       "epoch-16 training embeddings"},
}


def ft_identity_loss(arm, root=None, margin=0.2, scale=30):
    """The arm's synthetic loss (None for none), its identity file checked against the pinned sha256."""
    from criterion.fixed_identity_loss import FixedIdentityLoss
    from criterion.shaped_identity_loss import ShapedIdentityLoss
    from train_caarma_vox1_3p11_pk import sha256

    spec = FT_ARMS[arm]
    if spec["loss"] is None:
        return None
    path = (Path(root) if root is not None else ROOT) / spec["identity_file"][0]
    if sha256(path) != spec["identity_file"][1]:
        raise RuntimeError(f"Identity file changed: {path}")
    if spec["loss"] == "fixed":
        return FixedIdentityLoss.from_file(path, margin, scale)
    if spec["loss"] == "shaped":
        return ShapedIdentityLoss.from_file(path, **spec["params"], margin=margin, scale=scale)
    raise ValueError(f"Unknown synthetic loss {spec['loss']!r}")


def live_identities(arm, centres, targets, seed=0, steps=None):
    """Identities for the live arms from the current unit centres (on the centres' device)."""
    from criterion.live_identity_placement import midpoints, place_identities

    kind = LIVE_ARMS[arm]["identities"]
    if kind == "midpoint":
        return midpoints(centres, targets["parents"])
    if kind == "placed":
        extra = {} if steps is None else {"steps": steps}
        return place_identities(centres, targets["parents"], targets["targets"], targets["off_goal"],
                                targets["sep_max"], targets["share"], seed=seed, **extra)
    raise ValueError(f"Arm {arm!r} has no identities")


def source_generator(arm):
    """The arm's generator object (None for the source mixup)."""
    from criterion.repulsor_diffusion_generator import RepulsorDiffusionGenerator

    spec = SOURCE_ARMS[arm]
    if spec["generator"] is None:
        return None
    if spec["generator"] == "repulsor_diffusion":
        params = spec["params"]
        return RepulsorDiffusionGenerator(steps=params["steps"], lr=params["lr"], ddim_steps=params["ddim_steps"])
    raise ValueError(f"Unknown generator {spec['generator']!r}")
