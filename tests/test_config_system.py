"""Config system: composition, validation, hash identity. Torch-free except the last test."""

import copy
import os
import textwrap
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from caarma.config import load_config, run_hash, run_id, to_dict
from caarma.registry import ConfigError

ROOT = Path(__file__).resolve().parents[1]
ENV = {"CAARMA_TRAIN_MANIFEST": "/data/train.csv", "CAARMA_TRIAL_PATH": "/data/trials.txt",
       "CAARMA_VOX1_EVAL_ROOT": "/data/test/", "CAARMA_HUBERT_CACHE": "/cache", "CAARMA_RUN_ROOT": "/runs"}


class ConfigSystemTest(unittest.TestCase):
    def setUp(self):
        self._env = {k: os.environ.get(k) for k in ENV}
        os.environ.update(ENV)
        self.tmp = TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        base = yaml.safe_load((ROOT / "configs/base/caarma_3p11.yaml").read_text())
        (self.dir / "base.yaml").write_text(yaml.safe_dump(base))

    def tearDown(self):
        for k, v in self._env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        self.tmp.cleanup()

    def write(self, name, text):
        path = self.dir / name
        path.write_text(textwrap.dedent(text))
        return path

    def test_baseline_matches_the_3p11_recipe(self):
        config = load_config(ROOT / "configs/experiments/caarma_3p11.yaml")
        self.assertEqual(config.encoder.name, "mfa_conformer")
        self.assertEqual(config.generator.name, "midpoint")
        self.assertEqual(config.critic.params["schedule"], "paired")
        self.assertEqual((config.optim.lr, config.optim.warmup_steps, config.optim.decay_after_epoch,
                          config.optim.decay_gamma, config.optim.epochs), (2e-3, 2000, 16, 0.5, 30))
        self.assertEqual(config.data.batch_size, 50)
        self.assertEqual((config.dataset.name, config.dataset.params["crop_seconds"]), ("manifest_audio", 3.0))
        self.assertFalse(config.synthetic.shared_softmax)
        self.assertEqual((config.loss.params["margin"], config.loss.params["scale"]), (0.2, 30.0))
        self.assertEqual(config.data.train_manifest, "/data/train.csv")

    def test_override_merges_and_name_change_replaces_params(self):
        path = self.write("exp.yaml", """
            base: base.yaml
            name: exp
            optim: {lr: 1.0e-3}
            critic: {name: none}
        """)
        config = load_config(path)
        self.assertEqual(config.optim.lr, 1e-3)
        self.assertEqual(config.optim.warmup_steps, 2000)        # untouched keys survive
        self.assertEqual(config.critic.name, "none")
        self.assertEqual(config.critic.params, {})               # hubert params dropped with the name change

    def test_unknown_key_is_rejected(self):
        path = self.write("bad.yaml", """
            base: base.yaml
            name: bad
            optim: {learning_rate: 1.0e-3}
        """)
        with self.assertRaisesRegex(ConfigError, "unknown keys"):
            load_config(path)

    def test_wrong_type_is_rejected(self):
        path = self.write("bad.yaml", """
            base: base.yaml
            name: bad
            data: {batch_size: "fifty"}
        """)
        with self.assertRaisesRegex(ConfigError, "integer"):
            load_config(path)

    def test_unresolved_env_is_rejected(self):
        os.environ.pop("CAARMA_RUN_ROOT")
        with self.assertRaisesRegex(ConfigError, "Unresolved"):
            load_config(ROOT / "configs/experiments/caarma_3p11.yaml")

    def test_hash_ignores_paths_titles_and_key_order(self):
        a = load_config(ROOT / "configs/experiments/caarma_3p11.yaml")
        os.environ["CAARMA_TRAIN_MANIFEST"] = "/elsewhere/train.csv"
        path = self.write("same.yaml", """
            base: base.yaml
            output: {title: another_title, run_root: /tmp/x}
            name: caarma_3p11
        """)
        b = load_config(path)
        self.assertEqual(run_hash(a), run_hash(b))
        self.assertEqual(run_id(a), run_id(b))

    def test_hash_changes_with_any_scientific_value(self):
        a = load_config(ROOT / "configs/experiments/caarma_3p11.yaml")
        for override in ("compute: {seed: 7}", "optim: {lr: 1.0e-3}", "generator: {name: none}",
                         "data: {batch_size: 64}", "compute: {devices: 1}", "synthetic: {shared_softmax: true}",
                         "dataset: {params: {crop_seconds: 2.0}}"):
            path = self.write("x.yaml", f"base: base.yaml\nname: caarma_3p11\n{override}\n")
            self.assertNotEqual(run_hash(a), run_hash(load_config(path)), override)

    def test_scientific_dict_has_no_paths(self):
        flat = str(to_dict(load_config(ROOT / "configs/experiments/caarma_3p11.yaml"), scientific_only=True))
        for path in ENV.values():
            self.assertNotIn(path, flat)

    def test_every_experiment_config_loads(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("component validation imports torch")
        for path in sorted((ROOT / "configs/experiments").glob("*.yaml")):
            load_config(path, validate_components=True)

    def test_component_params_are_validated(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("component validation imports torch")
        load_config(ROOT / "configs/experiments/caarma_3p11.yaml", validate_components=True)
        for override, message in (("loss: {params: {margn: 0.3}}", "unknown params"),
                                  ("loss: {params: {margin: 1.5}}", "margin"),
                                  ("critic: {params: {schedule: sometimes}}", "schedule"),
                                  ("encoder: {name: resnet9000}", "Unknown encoder"),
                                  ("generator: {name: distribution, params: {noise: uniform}}", "noise"),
                                  ("dataset: {params: {crop_seconds: -1}}", "crop_seconds")):
            path = self.write("x.yaml", f"base: base.yaml\nname: x\n{override}\n")
            with self.assertRaisesRegex(ConfigError, message):
                load_config(path, validate_components=True)


if __name__ == "__main__":
    unittest.main()
