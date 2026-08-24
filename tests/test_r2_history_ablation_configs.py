import unittest
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).parent.parent
CONFIG_PATHS = {
    "contrast": REPO_ROOT / "configs" / "lfm2_350m_qlora_r2_history_contrast.yaml",
    "anchor_control": REPO_ROOT / "configs" / "lfm2_350m_qlora_r2_anchor_control.yaml",
}

COMMON_CONFIG = {
    "model": "LiquidAI/LFM2.5-350M-MLX-4bit",
    "train": True,
    "test": False,
    "fine_tune_type": "lora",
    "optimizer": "adamw",
    "resume_adapter_file": (
        "artifacts/checkpoints/lfm2_350m_qlora_r1_step_1200/adapters.safetensors"
    ),
    "num_layers": -1,
    "lora_parameters": {
        "rank": 16,
        "dropout": 0.05,
        "scale": 16,
    },
    "optimizer_config": {
        "adamw": {
            "weight_decay": 0.01,
            "bias_correction": True,
        }
    },
    "mask_prompt": True,
    "max_seq_length": 256,
    "seed": 42,
    "batch_size": 8,
    "grad_accumulation_steps": 1,
    "iters": 400,
    "learning_rate": 1.0e-5,
    "lr_schedule": None,
    "steps_per_report": 10,
    "steps_per_eval": 100,
    "val_batches": 25,
    "save_every": 100,
    "grad_checkpoint": False,
    "report_to": None,
}

ARM_CONFIG = {
    "contrast": {
        "data": "artifacts/datasets/classic_sft_r2_history_ablation/contrast",
        "adapter_path": "artifacts/adapters/lfm2_350m_qlora_r2_history_contrast",
        "project_name": "wordle-lm-r2-history-ablation",
    },
    "anchor_control": {
        "data": "artifacts/datasets/classic_sft_r2_history_ablation/anchor_control",
        "adapter_path": "artifacts/adapters/lfm2_350m_qlora_r2_anchor_control",
        "project_name": "wordle-lm-r2-history-ablation",
    },
}

ALLOWED_ARM_DIFFERENCES = frozenset({"data", "adapter_path"})


class TestR2HistoryAblationConfigs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.configs = {
            arm: yaml.safe_load(path.read_text()) for arm, path in CONFIG_PATHS.items()
        }

    def test_each_arm_has_the_exact_pinned_config(self):
        for arm, config in self.configs.items():
            with self.subTest(arm=arm):
                self.assertIsInstance(config, dict)
                self.assertEqual(config, COMMON_CONFIG | ARM_CONFIG[arm])

    def test_only_the_allowlisted_arm_settings_differ(self):
        contrast = self.configs["contrast"]
        control = self.configs["anchor_control"]
        differing_keys = {
            key for key in contrast if contrast[key] != control.get(key)
        } | {key for key in control if control[key] != contrast.get(key)}

        self.assertEqual(differing_keys, ALLOWED_ARM_DIFFERENCES)
        for key in ALLOWED_ARM_DIFFERENCES:
            self.assertNotEqual(contrast[key], control[key])

    def test_training_is_enabled_and_test_execution_is_locked(self):
        for arm, config in self.configs.items():
            with self.subTest(arm=arm):
                self.assertIs(config["train"], True)
                self.assertIs(config["test"], False)
                self.assertNotIn("test_batches", config)


if __name__ == "__main__":
    unittest.main()
