import ast
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]


def _config_value(name):
    pattern = re.compile(rf"^{re.escape(name)}:\s*(.+)$", re.MULTILINE)
    match = pattern.search(
        (ROOT / "config_psc_vox1_paper_aligned_single_gpu.yaml").read_text()
    )
    assert match, f"missing config key: {name}"
    return match.group(1).strip().strip('"')


def _task_method(name):
    tree = ast.parse((ROOT / "train_paper_aligned.py").read_text())
    task = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Task"
    )
    return next(node for node in task.body if isinstance(node, ast.FunctionDef) and node.name == name)


class SingleGpuFull309Test(unittest.TestCase):
    def test_config_keeps_historical_schedule_and_effective_batch(self):
        self.assertEqual(int(_config_value("devices")), 1)
        self.assertEqual(int(_config_value("batch_size")), 200)
        self.assertEqual(float(_config_value("init_lr")), 0.002)
        self.assertEqual(float(_config_value("discriminator_lr")), 0.0002)
        self.assertEqual(int(_config_value("warmup_step")), 2000)
        self.assertEqual(int(_config_value("lr_decay_after_epoch")), 16)
        self.assertEqual(float(_config_value("lr_decay_gamma")), 0.5)
        self.assertEqual(_config_value("lambda_adv_mode"), "dynamic")
        self.assertEqual(_config_value("gan_schedule"), "paired")
        self.assertEqual(int(_config_value("pretrain_epochs")), 15)
        self.assertEqual(int(_config_value("pretrain_g_steps")), 5)
        self.assertEqual(_config_value("sync_batchnorm"), "false")


    def test_validation_has_no_uninitialized_collective(self):
        source = (ROOT / "train_paper_aligned.py").read_text()
        method = _task_method("on_validation_epoch_end")
        calls = [
            node.func.attr
            for node in ast.walk(method)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "dist"
        ]
        self.assertIn("is_initialized", calls)
        self.assertIn("all_gather_object", calls)
        self.assertIn("dist.is_initialized()", source)


    def test_uses_non_ddp_strategy_but_preserves_ddp_path(self):
        source = (ROOT / "train_paper_aligned.py").read_text()
        self.assertIn("if requested_devices > 1", source)
        self.assertIn('else "auto"', source)
        self.assertIn("DDPStrategy(", source)


    def test_launcher_isolated_and_has_no_static_exclusion(self):
        source = (
            ROOT / "scripts/psc/train_vox1_paper_aligned_single_gpu.slurm"
        ).read_text()
        self.assertIn("#SBATCH --gpus=v100-32:1", source)
        self.assertIn("#SBATCH --ntasks-per-node=1", source)
        self.assertIn("#SBATCH --time=20:00:00", source)
        self.assertNotIn("#SBATCH --exclude=", source)
        self.assertIn("Refusing to overwrite", source)
