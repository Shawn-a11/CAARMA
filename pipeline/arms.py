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
