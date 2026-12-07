"""Modern packaging, OmegaConf + Pydantic v2 validation, Typer CLI, Protocol composition, and run_hash invariance.

Torch-free: runs on CPU CI (GitHub Actions and local laptop) in under a second.
"""

from __future__ import annotations

import json
import os
import textwrap
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from pydantic import BaseModel, ConfigDict
from typer.testing import CliRunner

from caarma.cli import app
from caarma.config import ConfigError, export_json_schema, load_config, run_hash, run_id
from caarma.protocols import (
    DatasetProtocol,
    FeatureExtractorProtocol,
    RealismCriticProtocol,
    SpeakerEncoderProtocol,
    SpeakerLossProtocol,
    StructureLossProtocol,
    SyntheticBatchProtocol,
    SyntheticGeneratorProtocol,
)
from caarma.registry import make_params, register

ROOT = Path(__file__).resolve().parents[1]
ENV = {
    "CAARMA_TRAIN_MANIFEST": "/data/train.csv",
    "CAARMA_TRIAL_PATH": "/data/trials.txt",
    "CAARMA_VOX1_EVAL_ROOT": "/data/test/",
    "CAARMA_HUBERT_CACHE": "/cache",
    "CAARMA_RUN_ROOT": "/runs",
}

# Frozen pre-refactor run_hash values captured from feat/open-readings (commit 430689a) before moving to
# OmegaConf + Pydantic v2. These MUST remain bit-identical so experiment deduplication never drifts.
PRE_REFACTOR_HASHES = {
    "configs/base/caarma_3p11.yaml": "113b69dbe59e7d141da936203754d61202279d4e2843505bff2cc243721d97ae",
    "configs/experiments/no_synthetic.yaml": "70ab69d54311bf5b8de0b0ebdf7d1125dd355d3f40320a5852e125258e44a25f",
    "configs/experiments/r2_borrowed.yaml": "a78b33c93d169f79b9f1c93cda893bc0312818285177cc62da8b3a905fe4a9b8",
    "configs/experiments/joint_diffusion.yaml": "facf0a6c9eb0ef65629ec3a95ecdb294efc5ccf846822e05a3fdb3b08e121a57",
    "configs/experiments/geovirt_subspace_gaussian.yaml": "5e85474d3551edb4d720c19a45362303a81705fc4744396ba9168bc3957188da",
    "configs/experiments/geovirt_partial_fc_10k.yaml": "a8c905747f500c24669d32c91468b47937d732a87d9fb3554d6618a01013a1f6",
    "configs/experiments/center_loss_control.yaml": "11b58615419764b7255b0e3fac26025de285d0599ad266a6ea32e1597d123cc8",
}


class ModernPackagingTest(unittest.TestCase):
    def setUp(self) -> None:
        self._env = {k: os.environ.get(k) for k in ENV}
        os.environ.update(ENV)
        self.tmp = TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        base = yaml.safe_load((ROOT / "configs/base/caarma_3p11.yaml").read_text())
        (self.dir / "base.yaml").write_text(yaml.safe_dump(base))

    def tearDown(self) -> None:
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def write(self, name: str, text: str) -> Path:
        path = self.dir / name
        path.write_text(textwrap.dedent(text))
        return path

    def test_pre_refactor_run_hashes_are_bit_identical(self) -> None:
        for rel_path, expected in PRE_REFACTOR_HASHES.items():
            cfg = load_config(ROOT / rel_path, validate_components=True)
            self.assertEqual(run_hash(cfg), expected, rel_path)

    def test_every_experiment_yaml_validates_torch_free(self) -> None:
        configs = sorted((ROOT / "configs/experiments").glob("*.yaml"))
        self.assertGreaterEqual(len(configs), 25)
        for path in configs:
            cfg = load_config(path, validate_components=True)
            self.assertEqual(cfg.name, path.stem)

    def test_omegaconf_interpolation_oc_env_and_dotlist_overrides(self) -> None:
        path = self.write(
            "interp.yaml",
            """
            base: base.yaml
            name: interp_exp
            output:
              run_root: ${oc.env:CAARMA_RUN_ROOT}
              title: run_${name}_e${optim.epochs}
            optim:
              epochs: 12
            """,
        )
        cfg = load_config(
            path,
            validate_components=True,
            overrides=["optim.lr=0.001", "critic.type=none", "compute.devices=1"],
        )
        self.assertEqual(cfg.output.title, "run_interp_exp_e12")
        self.assertEqual(cfg.optim.lr, 0.001)
        self.assertEqual(cfg.critic.name, "none")
        self.assertEqual(cfg.critic.params, {})
        self.assertEqual(cfg.compute.devices, 1)

    def test_type_discriminator_alias_and_cross_slot_compatibility(self) -> None:
        good = self.write(
            "type_alias.yaml",
            """
            base: base.yaml
            name: type_alias
            features: {type: waveform}
            encoder: {type: redimnet2, params: {mode: frozen, pretrained: false}}
            """,
        )
        cfg = load_config(good, validate_components=True)
        self.assertEqual((cfg.features.name, cfg.encoder.name), ("waveform", "redimnet2"))

        bad = self.write(
            "mismatch.yaml",
            """
            base: base.yaml
            name: mismatch
            features: {type: fbank}
            encoder: {type: redimnet2, params: {mode: frozen, pretrained: false}}
            """,
        )
        with self.assertRaisesRegex(ConfigError, "requires features/waveform"):
            load_config(bad, validate_components=True)

    def test_torch_free_component_param_validation_catches_errors(self) -> None:
        cases = (
            ("loss: {params: {margn: 0.3}}", "unknown params"),
            ("loss: {params: {margin: 1.5}}", "margin"),
            ("critic: {params: {schedule: sometimes}}", "schedule"),
            ("encoder: {name: resnet9000}", "Unknown encoder"),
            ("generator: {name: distribution, params: {noise: uniform}}", "noise"),
            ("dataset: {params: {crop_seconds: -1}}", "crop_seconds"),
            ("optim: {lr: true}", "number"),
        )
        for override, pattern in cases:
            path = self.write("bad.yaml", f"base: base.yaml\nname: bad\n{override}\n")
            with self.assertRaisesRegex(ConfigError, pattern, msg=override):
                load_config(path, validate_components=True)

    def test_json_schema_export_contains_discriminated_unions(self) -> None:
        schema = export_json_schema()
        self.assertIn("$defs", schema)
        self.assertIn("properties", schema)
        for slot in ("dataset", "features", "encoder", "loss", "generator", "critic", "structure"):
            self.assertIn(slot, schema["properties"])
        encoded = json.dumps(schema)
        self.assertIn("IdentityDiffusionParamsSchema", encoded)
        self.assertIn("ReDimNet2ParamsSchema", encoded)

    def test_typer_cli_validate_hash_and_schema(self) -> None:
        runner = CliRunner()
        cfg_path = str(ROOT / "configs/experiments/geovirt_subspace_gaussian.yaml")

        res_val = runner.invoke(app, ["validate", cfg_path])
        self.assertEqual(res_val.exit_code, 0, res_val.output)
        self.assertIn(PRE_REFACTOR_HASHES["configs/experiments/geovirt_subspace_gaussian.yaml"], res_val.output)

        res_hash = runner.invoke(app, ["hash", cfg_path])
        self.assertEqual(res_hash.exit_code, 0, res_hash.output)
        expected_id = run_id(load_config(cfg_path, validate_components=True))
        self.assertEqual(
            res_hash.output.strip(),
            f"{expected_id} {PRE_REFACTOR_HASHES['configs/experiments/geovirt_subspace_gaussian.yaml']}",
        )

        schema_out = self.dir / "schema.json"
        res_schema = runner.invoke(app, ["schema", "--out", str(schema_out)])
        self.assertEqual(res_schema.exit_code, 0, res_schema.output)
        loaded_schema = json.loads(schema_out.read_text())
        self.assertIn("properties", loaded_schema)

        bad_path = self.write("cli_bad.yaml", "base: base.yaml\nname: cli_bad\noptim: {lr: -1}\n")
        res_bad = runner.invoke(app, ["validate", str(bad_path)])
        self.assertNotEqual(res_bad.exit_code, 0)

    def test_composition_protocols_need_no_caarma_base_class(self) -> None:
        class PlainBatch:
            def __init__(self) -> None:
                self.embeddings = None
                self.labels = None
                self.class_weights = None

        class PlainDataset:
            def datamodule(self, data_cfg):
                return data_cfg

        class PlainFeatures:
            def __call__(self, waveform):
                return waveform

        class PlainEncoder:
            embedding_dim = 192

            def __call__(self, features):
                return features

        class PlainLoss:
            W = None

            def real(self, embeddings, labels):
                return embeddings, labels

            def synthetic(self, batch):
                return batch.embeddings, batch.labels

            def shared(self, embeddings, labels, batch):
                return embeddings, batch.embeddings, labels

        class PlainGenerator:
            fit_epoch = None
            needs_shared_softmax = False

            def generate(self, embeddings, labels, class_weights):
                return PlainBatch()

        class PlainCritic:
            active = False

            def updates(self, epoch, batch_idx):
                return ("g",)

            def d_loss(self, real, fake):
                return 0.0

            def g_loss(self, real, fake):
                return 0.0

            def adversarial_weight(self, epoch, real_loss, g_loss):
                return 0.0

        class PlainStructure:
            def __call__(self, embeddings, labels):
                return 0.0

            def stats(self):
                return None

        self.assertIsInstance(PlainBatch(), SyntheticBatchProtocol)
        self.assertIsInstance(PlainDataset(), DatasetProtocol)
        self.assertIsInstance(PlainFeatures(), FeatureExtractorProtocol)
        self.assertIsInstance(PlainEncoder(), SpeakerEncoderProtocol)
        self.assertIsInstance(PlainLoss(), SpeakerLossProtocol)
        self.assertIsInstance(PlainGenerator(), SyntheticGeneratorProtocol)
        self.assertIsInstance(PlainCritic(), RealismCriticProtocol)
        self.assertIsInstance(PlainStructure(), StructureLossProtocol)

    def test_registry_supports_pydantic_params_without_inheritance(self) -> None:
        class DummyParams(BaseModel):
            model_config = ConfigDict(extra="forbid", frozen=True)
            alpha: float = 0.5

        @register("structure", "_test_pydantic_plain")
        class PlainPydanticStructure:
            Params = DummyParams

            def __init__(self, params: DummyParams, **_kwargs) -> None:
                self.params = params

        try:
            parsed = make_params("structure", "_test_pydantic_plain", {"alpha": 1.25})
            self.assertEqual(parsed.alpha, 1.25)
            with self.assertRaisesRegex(ConfigError, "unknown params"):
                make_params("structure", "_test_pydantic_plain", {"typo": 1.0})
        finally:
            from caarma.registry import _REGISTRY

            _REGISTRY["structure"].pop("_test_pydantic_plain", None)

    def test_resume_fields_preserve_run_hash_and_euclidean_arm_validates(self) -> None:
        base_cfg = load_config(ROOT / "configs/experiments/geovirt_subspace_gaussian.yaml", validate_components=True)
        resumed_cfg = load_config(
            ROOT / "configs/experiments/geovirt_subspace_gaussian.yaml",
            validate_components=True,
            overrides=["resume_checkpoint=/tmp/before_ep16.ckpt", "resume_mode=branch"],
        )
        self.assertEqual(run_hash(base_cfg), run_hash(resumed_cfg))

        euc_cfg = load_config(ROOT / "configs/experiments/geovirt_euclidean.yaml", validate_components=True)
        self.assertEqual(euc_cfg.generator.params["transport_mode"], "euclidean")
        self.assertNotEqual(run_hash(euc_cfg), run_hash(base_cfg))

        bad_euc = self.write(
            "bad_euc.yaml",
            """
            base: base.yaml
            name: bad_euc
            generator:
              name: identity_diffusion
              params: {recordings: diffusion, transport_mode: euclidean}
            """,
        )
        with self.assertRaisesRegex(ConfigError, "transport_mode"):
            load_config(bad_euc, validate_components=True)

    def test_global_threshold_frr_breakdown_locks_to_single_threshold(self) -> None:
        from caarma.metrics import breakdown_frr_at_threshold

        # Target trials only: 2 same-video (scores 0.85, 0.90), 2 cross-video (scores 0.30, 0.60),
        # plus 1 impostor trial. Global threshold tau = 0.50 must apply uniformly to every subset.
        trials = [
            ("1", "id10270/vidA/00001.wav", "id10270/vidA/00002.wav"),
            ("1", "id10270/vidA/00001.wav", "id10270/vidA/00003.wav"),
            ("1", "id10270/vidA/00001.wav", "id10270/vidB/00001.wav"),
            ("1", "id10270/vidA/00001.wav", "id10270/vidC/00001.wav"),
            ("0", "id10270/vidA/00001.wav", "id10271/vidX/00001.wav"),
        ]
        scores = [0.85, 0.90, 0.30, 0.60, 0.10]
        durations = {
            "id10270/vidA/00001.wav": 5.0,
            "id10270/vidA/00002.wav": 5.0,
            "id10270/vidA/00003.wav": 2.5,
            "id10270/vidB/00001.wav": 3.2,
            "id10270/vidC/00001.wav": 6.0,
            "id10271/vidX/00001.wav": 5.0,
        }
        out = breakdown_frr_at_threshold(trials, scores, threshold=0.50, durations_sec=durations)
        self.assertEqual(out["threshold"], 0.50)
        self.assertAlmostEqual(out["overall_frr"], 0.25)
        self.assertAlmostEqual(out["same_video_frr"], 0.0)
        self.assertAlmostEqual(out["cross_video_frr"], 0.5)
        self.assertAlmostEqual(out["short_lt4s_frr"], 0.5)  # 1 miss (vidB 0.30) out of 2 short target pairs

    def test_subset_manifest_zero_overlap_and_warmup_scaling(self) -> None:
        from tools.build_vox1_subset_manifest import (
            build_subset_manifest,
            recommend_warmup_steps,
            select_speakers,
        )

        dev_root = self.dir / "vox1_dev_wav"
        for i in range(10):
            d = dev_root / f"id100{i:02d}" / "vid0"
            d.mkdir(parents=True)
            (d / "00001.wav").write_bytes(b"RIFF")
            (d / "00002.wav").write_bytes(b"RIFF")
        trial_path = self.dir / "veri_test2.txt"
        trial_path.write_text(
            "1 id10270/a/00001.wav id10270/b/00002.wav\n"
            "0 id10270/a/00001.wav id10271/c/00001.wav\n"
        )
        out_csv = self.dir / "subset.csv"
        summary = build_subset_manifest(
            dev_root, trial_path, out_csv, num_speakers=6, seed=42, global_batch_size=4
        )
        self.assertEqual(summary["selected_speakers"], 6)
        self.assertEqual(summary["utterances"], 12)
        self.assertEqual(summary["overlap_count"], 0)
        self.assertTrue(out_csv.is_file())

        # Leakage must raise immediately
        with self.assertRaisesRegex(ValueError, "DATA LEAKAGE"):
            select_speakers(["id10001", "id10270"], num_speakers=2, seed=42, forbidden_speakers={"id10270"})

        # 300-speaker warmup scaling: ~37,000 utterances, batch 200 -> 185 steps/epoch -> ~500 warmup steps
        steps, warmup = recommend_warmup_steps(37000, global_batch_size=200)
        self.assertEqual(steps, 185)
        self.assertEqual(warmup, 500)

    def test_caarma_3p09_config_and_cli_check_show_diff(self) -> None:
        cfg309 = load_config(ROOT / "configs/experiments/caarma_3p09.yaml", validate_components=True)
        cfg311 = load_config(ROOT / "configs/experiments/caarma_3p11.yaml", validate_components=True)
        self.assertEqual(cfg309.optim.lr, 1e-3)
        self.assertEqual(cfg309.optim.step_size_epochs, 4)
        self.assertIsNone(cfg309.optim.decay_after_epoch)
        self.assertEqual(cfg309.critic.params["schedule"], "source_state_machine")
        self.assertEqual(cfg309.critic.params["reduction"], "mean")
        self.assertEqual(cfg309.critic.params["lr"], 1e-5)
        self.assertTrue(cfg309.compute.sync_batchnorm)
        self.assertNotEqual(run_hash(cfg309), run_hash(cfg311))

        # Cannot set both step_size_epochs and decay_after_epoch
        bad_sched = self.write("bad_sched.yaml", "base: base.yaml\nname: bad_sched\noptim: {step_size_epochs: 4}\n")
        with self.assertRaisesRegex(ConfigError, "step_size_epochs"):
            load_config(bad_sched, validate_components=True)

        runner = CliRunner()
        p309 = str(ROOT / "configs/experiments/caarma_3p09.yaml")
        p311 = str(ROOT / "configs/experiments/caarma_3p11.yaml")

        res_check = runner.invoke(app, ["check", p309])
        self.assertEqual(res_check.exit_code, 0, res_check.output)
        self.assertIn(f"OK caarma_3p09 (hash {run_hash(cfg309)[:8]})", res_check.output)

        res_show = runner.invoke(app, ["show", p309])
        self.assertEqual(res_show.exit_code, 0, res_show.output)
        self.assertIn("step_size_epochs: 4", res_show.output)
        self.assertIn(run_hash(cfg309), res_show.output)

        res_diff = runner.invoke(app, ["diff", p309, p311, "--scientific-only"])
        self.assertEqual(res_diff.exit_code, 0, res_diff.output)
        self.assertIn("optim.lr: 0.001 -> 0.002", res_diff.output)
        self.assertIn("optim.step_size_epochs: 4 -> <unset>", res_diff.output)
        self.assertIn('critic.params.schedule: "source_state_machine" -> "paired"', res_diff.output)

    def test_identity_diffusion_spectrum_defaults_preserve_run_hash(self) -> None:
        for rel_path in (
            "configs/experiments/geovirt_subspace_gaussian.yaml",
            "configs/experiments/geovirt_partial_fc_10k.yaml",
        ):
            expected = PRE_REFACTOR_HASHES[rel_path]
            base_cfg = load_config(ROOT / rel_path, validate_components=True)
            self.assertEqual(run_hash(base_cfg), expected)
            explicit_default_cfg = load_config(
                ROOT / rel_path,
                validate_components=True,
                overrides=[
                    "generator.params.spectrum_alpha=1.0",
                    "generator.params.active_var_cutoff=1.0",
                    "generator.params.subspace_residual=isotropic",
                ],
            )
            self.assertEqual(run_hash(explicit_default_cfg), expected)

        tempered_cfg = load_config(
            ROOT / "configs/experiments/geovirt_subspace_gaussian.yaml",
            validate_components=True,
            overrides=[
                "generator.params.active_var_cutoff=0.99",
                "generator.params.spectrum_alpha=0.7",
                "generator.params.subspace_residual=anisotropic",
            ],
        )
        self.assertNotEqual(
            run_hash(tempered_cfg),
            PRE_REFACTOR_HASHES["configs/experiments/geovirt_subspace_gaussian.yaml"],
        )

        for bad_override, pattern in (
            ("generator: {name: identity_diffusion, params: {subspace_dim: 8, spectrum_alpha: 0.0}}", "spectrum_alpha"),
            (
                "generator: {name: identity_diffusion, params: {subspace_dim: 8, active_var_cutoff: 1.2}}",
                "active_var_cutoff",
            ),
            (
                "generator: {name: identity_diffusion, params: {subspace_dim: 0, active_var_cutoff: 0.99}}",
                "subspace_dim > 0",
            ),
        ):
            bad_path = self.write("bad_spec.yaml", f"base: base.yaml\nname: bad_spec\n{bad_override}\n")
            with self.assertRaisesRegex(ConfigError, pattern):
                load_config(bad_path, validate_components=True)

    def test_conic_diagnostics_math_invariants(self) -> None:
        import numpy as np
        from tools.geovirt_conic_diagnostics import (
            conic_angles_deg,
            convex_hull_2d,
            in_hull_2d,
            log_map_sphere,
            parallel_transport_sphere,
            sample_active_tempered,
            unit_rows,
        )

        rng = np.random.default_rng(7)
        train_W = unit_rows(rng.standard_normal((24, 32)))
        slerp = unit_rows(train_W[:10] + train_W[10:20])
        self.assertLess(float(np.max(conic_angles_deg(train_W, slerp))), 1e-4)
        self.assertLess(float(np.max(conic_angles_deg(train_W, slerp, k_nn=8))), 1e-4)

        # Strictly orthogonal direction lies at 90 degrees when train_W lives in first 16 coords
        sub_W = np.zeros((20, 32), dtype=np.float64)
        sub_W[:, :16] = unit_rows(rng.standard_normal((20, 16)))
        orth_q = np.zeros((3, 32), dtype=np.float64)
        orth_q[:, 16] = 1.0
        self.assertTrue(np.allclose(conic_angles_deg(sub_W, orth_q), 90.0, atol=1e-6))

        # Rank-10 dataset in 32-D: active-tempered sampling puts zero variance into 22 null coordinates
        rank10 = np.zeros((40, 32), dtype=np.float64)
        rank10[:, :10] = rng.standard_normal((40, 10))
        rank10 = unit_rows(rank10)
        drawn, r_act = sample_active_tempered(rank10, 32, active_var_cutoff=0.99, spectrum_alpha=0.7, rng=rng)
        self.assertLessEqual(r_act, 10)
        self.assertTrue(np.allclose(np.linalg.norm(drawn, axis=1), 1.0, atol=1e-10))
        self.assertLess(float(np.max(np.abs(drawn[:, 10:]))), 1e-12)

        # 2-D convex hull check
        square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        hull = convex_hull_2d(square)
        self.assertEqual(len(hull), 4)
        self.assertEqual(in_hull_2d(hull, np.array([[0.5, 0.5], [1.5, 0.5]])).tolist(), [True, False])

        # Parallel transport preserves norm and target tangency
        src = unit_rows(rng.standard_normal((1, 32)))[0]
        dst = unit_rows(rng.standard_normal((1, 32)))[0]
        pts = unit_rows(src[None, :] + 0.2 * rng.standard_normal((8, 32)))
        vt = log_map_sphere(src, pts)
        vp = parallel_transport_sphere(vt, src, dst)
        self.assertLess(float(np.max(np.abs(vp @ dst))), 1e-12)
        self.assertTrue(np.allclose(np.linalg.norm(vp, axis=1), np.linalg.norm(vt, axis=1), atol=1e-12))

    def test_single_task_slurm_ddp_detection(self) -> None:
        from caarma.slurm import is_single_task_slurm_ddp

        # Delta sbatch --nodes=1 --ntasks-per-node=1 --gpus-per-node=4 (Incident 24980237)
        self.assertTrue(is_single_task_slurm_ddp(4, 1, {"SLURM_JOB_ID": "24980237", "SLURM_NTASKS_PER_NODE": "1"}))
        self.assertTrue(is_single_task_slurm_ddp(4, 1, {"SLURM_JOB_ID": "24980237", "SLURM_NTASKS_PER_NODE": "1(x1)"}))
        self.assertTrue(is_single_task_slurm_ddp(2, 1, {"SLURM_JOB_ID": "24980237", "SLURM_NTASKS": "1"}))
        # Multi-task srun (--ntasks-per-node=4) keeps standard SLURMEnvironment
        self.assertFalse(is_single_task_slurm_ddp(4, 1, {"SLURM_JOB_ID": "24980237", "SLURM_NTASKS_PER_NODE": "4"}))
        # Single-GPU, multi-node, and non-Slurm launches do not trigger the override
        self.assertFalse(is_single_task_slurm_ddp(1, 1, {"SLURM_JOB_ID": "24980237", "SLURM_NTASKS_PER_NODE": "1"}))
        self.assertFalse(is_single_task_slurm_ddp(4, 2, {"SLURM_JOB_ID": "24980237", "SLURM_NTASKS_PER_NODE": "1"}))
        self.assertFalse(is_single_task_slurm_ddp(4, 1, {"SLURM_NTASKS_PER_NODE": "1"}))

    def test_decoupled_real_softmax_schema_hash_and_full_1211_configs(self) -> None:
        # decoupled_real_softmax: true requires shared_softmax: true
        bad = self.write(
            "bad_decoupled.yaml",
            "base: base.yaml\nname: bad_decoupled\nsynthetic: {shared_softmax: false, decoupled_real_softmax: true}\n",
        )
        with self.assertRaises(ConfigError):
            load_config(bad, validate_components=True)

        # Default decoupled_real_softmax=false preserves exact pre-refactor hash
        for rel, expected in PRE_REFACTOR_HASHES.items():
            cfg = load_config(ROOT / rel, validate_components=True)
            self.assertEqual(run_hash(cfg), expected, rel)

        # Validate full 1,211-speaker 6-arm configs (B0 = no_synthetic + 5 branched arms)
        b0 = load_config(ROOT / "configs/experiments/no_synthetic.yaml", validate_components=True)
        b2 = load_config(ROOT / "configs/experiments/vox1_full_b2_center_loss.yaml", validate_components=True)
        b3 = load_config(ROOT / "configs/experiments/vox1_full_b3_decoupled.yaml", validate_components=True)
        b3d = load_config(ROOT / "configs/experiments/vox1_full_b3_detached.yaml", validate_components=True)
        b4 = load_config(ROOT / "configs/experiments/vox1_full_b4_coupled_mild.yaml", validate_components=True)
        b5 = load_config(ROOT / "configs/experiments/vox1_full_b5_euc_decoupled.yaml", validate_components=True)

        for cfg in (b0, b2, b3, b3d, b4, b5):
            self.assertEqual(cfg.optim.warmup_steps, 2000)
            self.assertEqual(cfg.optim.epochs, 30)
            self.assertEqual(cfg.data.batch_size, 50)
            self.assertEqual(cfg.compute.devices, 4)

        self.assertTrue(b3.synthetic.decoupled_real_softmax)
        self.assertEqual(b3.generator.params["active_var_cutoff"], 0.99)
        self.assertEqual(b3.generator.params["spectrum_alpha"], 0.7)
        self.assertEqual(b3.generator.params["subspace_residual"], "anisotropic")
        self.assertFalse(b3d.generator.params["borrow_gradient"])
        self.assertFalse(b4.synthetic.decoupled_real_softmax)
        self.assertEqual(b4.generator.params["classes_per_batch"] + b4.generator.params["neg_classes_per_batch"], 1000)
        self.assertEqual(b5.generator.params["transport_mode"], "euclidean")
        self.assertNotEqual(run_hash(b3), run_hash(b4))

    def test_effective_rank_and_score_tail_stats(self) -> None:
        import numpy as np

        from caarma.metrics import effective_rank, score_tail_stats

        # Orthogonal unit vectors in R^8 centered -> 7 non-zero equal eigenvalues => erank == 7.0
        er = effective_rank(np.eye(8, dtype=np.float64))
        self.assertAlmostEqual(er, 7.0, places=5)

        stats = score_tail_stats([1, 1, 1, 0, 0, 0], [0.9, 0.7, 0.5, 0.1, 0.2, 0.4])
        self.assertAlmostEqual(stats["test_target_cos_mean"], 0.7, places=6)
        self.assertAlmostEqual(stats["test_target_cos_p05"], 0.52, places=6)
        self.assertAlmostEqual(stats["test_impostor_cos_mean"], 7.0 / 30.0, places=6)
        self.assertAlmostEqual(stats["test_impostor_cos_p95"], 0.38, places=6)


if __name__ == "__main__":
    unittest.main()
