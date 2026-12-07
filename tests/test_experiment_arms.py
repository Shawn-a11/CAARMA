"""Every experiment arm differs from its parent by exactly the settings declared here, and no two configs share a hash.
Torch-free: it only reads the YAML. Add a line here when you add an arm (docs/experiment_arms.md)."""

import os
import unittest
from pathlib import Path

from caarma.config import load_config, run_hash, to_dict

ROOT = Path(__file__).resolve().parents[1]
ENV = {name: f"/x/{name}" for name in ("CAARMA_TRAIN_MANIFEST", "CAARMA_TRIAL_PATH", "CAARMA_VOX1_EVAL_ROOT",
                                       "CAARMA_HUBERT_CACHE", "CAARMA_RUN_ROOT")}
G, S, E = "generator.params.", "structure.params.", "encoder.params."

# arm: (parent, settings that differ). "critic", "generator" and "structure" mean that whole component.
ARMS = {
    # A. our idea, one change at a time
    "r1_gaussian": ("no_synthetic", {"generator", "synthetic.weight", "synthetic.shared_softmax",
                                     "synthetic.shared_start_epoch"}),
    "r2_borrowed": ("r1_gaussian", {G + "recordings"}),
    "r2_borrowed_detached": ("r2_borrowed", {G + "borrow_gradient"}),
    "r2_borrowed_weight_1n": ("r2_borrowed", {"synthetic.weight"}),
    "r3_diffusion_identity": ("r2_borrowed", {G + "identity"}),
    # B. readings of the joint framework
    "joint_diffusion": ("joint_control", {"generator"}),
    "joint_diffusion_stopgrad": ("joint_diffusion", {G + "joint"}),
    "joint_gaussian_identity": ("joint_diffusion", {G + "identity"}),
    "joint_diffusion_coordinate": ("joint_diffusion", {G + "identity"}),
    "joint_diffusion_distribution": ("joint_diffusion", {G + "recordings"}),
    "joint_diffusion_structure_embedding": ("joint_diffusion", {S + "space"}),
    "joint_diffusion_structure_display": ("joint_diffusion", {S + "train_encoder"}),
    "joint_diffusion_no_structure": ("joint_diffusion", {"structure"}),
    "joint_diffusion_persistent": ("joint_diffusion", {G + "refresh_every"}),
    "joint_diffusion_weight01": ("joint_diffusion", {"synthetic.weight"}),
    "joint_borrowed": ("joint_diffusion_weight01", {G + "recordings"}),
    "joint_borrowed_denoiser": ("joint_borrowed", {G + "denoise_recordings"}),
    # C. discriminator
    "no_critic": ("caarma_3p11", {"critic"}),
    "caarma_redimnet_critic": ("caarma_3p11", {"critic"}),
    # D. encoder
    "redimnet2_full": ("redimnet2_lora", {E + "mode"}),
    "redimnet2_head": ("redimnet2_lora", {E + "mode", E + "output_head"}),
    "redimnet2_lora_pacmap_diffusion": ("redimnet2_lora", {"structure", "generator", "synthetic.shared_softmax",
                                                           "synthetic.shared_start_epoch"}),
    "redimnet2_full_pacmap_diffusion": ("redimnet2_lora_pacmap_diffusion", {E + "mode"}),
    "redimnet2_head_pacmap_diffusion": ("redimnet2_lora_pacmap_diffusion", {E + "mode", E + "output_head"}),
    # E. GeoVirt modules and reviewer-proofing controls
    "center_loss_control": ("no_synthetic", {"structure"}),
    "geovirt_ema_mean": ("r2_borrowed", {G + "residual_base"}),
    "geovirt_pure_tangent": ("geovirt_ema_mean", {G + "use_identity_offset"}),
    "geovirt_subspace_gaussian": ("geovirt_pure_tangent", {G + "subspace_dim"}),
    "geovirt_subspace_diffusion": ("geovirt_subspace_gaussian", {G + "identity"}),
    "geovirt_detached": ("geovirt_subspace_gaussian", {G + "borrow_gradient"}),
    "geovirt_euclidean": ("geovirt_subspace_gaussian", {G + "transport_mode"}),
    "geovirt_partial_fc_10k": ("geovirt_subspace_gaussian", {G + "bank_size", G + "neg_classes_per_batch",
                                                             G + "mutual_crowding"}),
    # F. Vox1-300 surgical 4-arm fast validation (mild virtual ratio K_active=800, scaled warmup, 1xA40 batch 200)
    "vox1_300_b0": ("no_synthetic", {"optim.warmup_steps", "data.batch_size", "compute.devices"}),
    "vox1_300_b2_center_loss": ("vox1_300_b0", {"structure"}),
    "vox1_300_b3_geovirt_mild": ("vox1_300_b0", {"generator", "synthetic.weight", "synthetic.shared_softmax",
                                                 "synthetic.shared_start_epoch"}),
    "vox1_300_b4_geovirt_mild_detached": ("vox1_300_b3_geovirt_mild", {G + "borrow_gradient"}),
    # G. Full 1,211-speaker VoxCeleb1 main matrix (standard 3.11 beat, B0 = no_synthetic, active-spectrum tempering)
    "vox1_full_b2_center_loss": ("no_synthetic", {"structure"}),
    "vox1_full_b3_decoupled": ("no_synthetic", {"generator", "synthetic.weight", "synthetic.shared_softmax",
                                                "synthetic.shared_start_epoch", "synthetic.decoupled_real_softmax"}),
    "vox1_full_b3_detached": ("vox1_full_b3_decoupled", {G + "borrow_gradient"}),
    "vox1_full_b4_coupled_mild": ("vox1_full_b3_decoupled", {G + "neg_classes_per_batch",
                                                             "synthetic.decoupled_real_softmax"}),
    "vox1_full_b5_euc_decoupled": ("vox1_full_b3_decoupled", {G + "transport_mode"}),
}


def flat(value, prefix=""):
    if isinstance(value, dict) and value:
        return {k: v for key, item in value.items() for k, v in flat(item, f"{prefix}{key}.").items()}
    return {prefix[:-1]: value}


class ExperimentArmsTest(unittest.TestCase):
    def setUp(self):
        self._env = {k: os.environ.get(k) for k in ENV}
        os.environ.update(ENV)

    def tearDown(self):
        for k, v in self._env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def load(self, name):
        return load_config(ROOT / "configs/experiments" / f"{name}.yaml")

    def test_each_arm_changes_only_what_it_declares(self):
        missing = object()
        for arm, (parent, declared) in ARMS.items():
            a, b = (flat(to_dict(self.load(n), scientific_only=True)) for n in (arm, parent))
            changed = {k for k in set(a) | set(b) if a.get(k, missing) != b.get(k, missing)}
            covered = {d for d in declared for k in changed if k == d or k.startswith(d + ".")}
            extra = {k for k in changed if not any(k == d or k.startswith(d + ".") for d in declared)}
            self.assertEqual((extra, declared - covered), (set(), set()), arm)

    def test_name_matches_the_file_and_hashes_are_unique(self):
        seen = {}
        for path in sorted((ROOT / "configs/experiments").glob("*.yaml")):
            config = self.load(path.stem)
            self.assertEqual(config.name, path.stem)
            digest = run_hash(config)
            self.assertNotIn(digest, seen, f"{path.stem} is the same experiment as {seen.get(digest)}")
            seen[digest] = path.stem


if __name__ == "__main__":
    unittest.main()
