import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'scripts'))

from package_adapter_checkpoint import package_checkpoint


class TestPackageAdapterCheckpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.tmp.name) / 'run'
        self.run_dir.mkdir()
        (self.run_dir / 'adapter_config.json').write_text(json.dumps({'rank': 16}))
        (self.run_dir / '0000100_adapters.safetensors').write_bytes(b'weights-100')
        (self.run_dir / '0000200_adapters.safetensors').write_bytes(b'weights-200')
        (self.run_dir / 'adapters.safetensors').write_bytes(b'weights-latest')

    def tearDown(self):
        self.tmp.cleanup()

    def output_dir(self, name='out'):
        return Path(self.tmp.name) / name

    def test_packages_selected_step(self):
        out = self.output_dir()
        manifest = package_checkpoint(self.run_dir, 100, out)

        self.assertEqual((out / 'adapters.safetensors').read_bytes(), b'weights-100')
        self.assertEqual(
            json.loads((out / 'adapter_config.json').read_text()), {'rank': 16}
        )
        self.assertEqual(manifest['step'], 100)
        self.assertIn('adapter_config', manifest)
        self.assertIn('adapters_safetensors', manifest)
        self.assertTrue((out / 'manifest.json').exists())

    def test_manifest_hashes_match_source(self):
        out = self.output_dir()
        manifest = package_checkpoint(self.run_dir, 200, out)

        self.assertEqual(
            manifest['adapters_safetensors']['source']['sha256'],
            manifest['adapters_safetensors']['destination']['sha256'],
        )
        self.assertEqual(
            manifest['adapters_safetensors']['source']['size_bytes'], len(b'weights-200')
        )

    def test_does_not_mutate_source(self):
        out = self.output_dir()
        package_checkpoint(self.run_dir, 100, out)

        self.assertEqual(
            (self.run_dir / '0000100_adapters.safetensors').read_bytes(), b'weights-100'
        )
        self.assertEqual(
            (self.run_dir / '0000200_adapters.safetensors').read_bytes(), b'weights-200'
        )

    def test_refuses_missing_step(self):
        out = self.output_dir()
        with self.assertRaises(FileNotFoundError):
            package_checkpoint(self.run_dir, 999, out)
        self.assertFalse(out.exists())

    def test_refuses_missing_adapter_config(self):
        (self.run_dir / 'adapter_config.json').unlink()
        out = self.output_dir()
        with self.assertRaises(FileNotFoundError):
            package_checkpoint(self.run_dir, 100, out)

    def test_refuses_malformed_adapter_config(self):
        (self.run_dir / 'adapter_config.json').write_text('not json')
        out = self.output_dir()
        with self.assertRaises(ValueError):
            package_checkpoint(self.run_dir, 100, out)

    def test_refuses_nonempty_output_dir(self):
        out = self.output_dir()
        out.mkdir()
        (out / 'existing.txt').write_text('do not touch')
        with self.assertRaises(FileExistsError):
            package_checkpoint(self.run_dir, 100, out)

    def test_refuses_empty_weights_file(self):
        (self.run_dir / '0000100_adapters.safetensors').write_bytes(b'')
        out = self.output_dir()
        with self.assertRaises(ValueError):
            package_checkpoint(self.run_dir, 100, out)

    def test_refuses_non_positive_step(self):
        out = self.output_dir()
        with self.assertRaises(ValueError):
            package_checkpoint(self.run_dir, 0, out)


if __name__ == '__main__':
    unittest.main()
