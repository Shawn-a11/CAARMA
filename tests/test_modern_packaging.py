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


if __name__ == "__main__":
    unittest.main()
