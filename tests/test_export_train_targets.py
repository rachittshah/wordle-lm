import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
SCRIPT = REPO_ROOT / 'scripts' / 'export_train_targets.py'
FIXTURES = REPO_ROOT / 'tests' / 'fixtures'


class TestExportTrainTargetsScript(unittest.TestCase):
    def test_exports_reconstructed_train_targets(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / 'train_targets.txt'
            result = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    '--solutions', str(FIXTURES / 'solutions.txt'),
                    '--guesses', str(FIXTURES / 'allowed_guesses.txt'),
                    '--dataset-manifest', str(FIXTURES / 'dataset_manifest.json'),
                    '--output', str(output),
                ],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            words = [w for w in output.read_text().splitlines() if w]
            self.assertEqual(sorted(words), ['eerie', 'robot', 'speed'])

    def test_bad_manifest_hard_fails_without_writing_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / 'train_targets.txt'
            result = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    '--solutions', str(FIXTURES / 'solutions.txt'),
                    '--guesses', str(FIXTURES / 'allowed_guesses.txt'),
                    '--dataset-manifest', str(Path(tmpdir) / 'missing.json'),
                    '--output', str(output),
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
