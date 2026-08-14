import re
import unittest
from pathlib import Path


CONFIG = Path(__file__).parent.parent / "configs" / "lfm2_350m_qlora_r1_dagger.yaml"


class TestR1Config(unittest.TestCase):
    def setUp(self):
        self.text = CONFIG.read_text()

    def assert_setting(self, key, value):
        pattern = rf"(?m)^{re.escape(key)}:\s*{re.escape(value)}\s*(?:#.*)?$"
        self.assertRegex(self.text, pattern)

    def test_training_and_test_lock_settings(self):
        self.assert_setting("train", "true")
        self.assert_setting("test", "false")
        self.assert_setting("fine_tune_type", "lora")
        self.assert_setting("mask_prompt", "true")

    def test_fresh_base_and_safe_output_paths(self):
        self.assert_setting("resume_adapter_file", "null")
        self.assertIn('data: "artifacts/datasets/classic_sft_r1_dagger"', self.text)
        self.assertIn('adapter_path: "artifacts/adapters/lfm2_350m_qlora_r1_dagger"', self.text)
        self.assertNotIn("lfm2_350m_qlora_r0_600_v2/adapters.safetensors", self.text)

    def test_lora_shape_and_schedule_are_pinned(self):
        for fragment in (
            "num_layers: -1",
            "rank: 16",
            "dropout: 0.05",
            "scale: 16",
            "max_seq_length: 256",
            "batch_size: 8",
            "grad_accumulation_steps: 1",
            "iters: 1200",
            "learning_rate: 5.0e-5",
            "steps_per_eval: 100",
            "save_every: 100",
        ):
            self.assertIn(fragment, self.text)


if __name__ == "__main__":
    unittest.main()
