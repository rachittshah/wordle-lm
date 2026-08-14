import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / 'src'))

from wordle_lm.identity import (  # noqa: E402
    gather_adapter_identity,
    gather_code_identity,
    gather_feedback_matrix_identity,
    gather_model_identity,
)
from wordle_lm.lexicon import Lexicon  # noqa: E402
from wordle_lm.patterns import FeedbackMatrix  # noqa: E402


def _sha256(data: bytes):
    return hashlib.sha256(data).hexdigest()


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, str):
        path.write_text(content)
    else:
        path.write_bytes(content)


def _make_fake_model_dir(root):
    model_dir = root / 'fake_model'
    config = {
        'architectures': ['FakeForCausalLM'],
        'model_type': 'fake',
        'hidden_size': 64,
        'num_hidden_layers': 2,
        'vocab_size': 1000,
        'quantization': {'bits': 4},
    }
    _write(model_dir / 'config.json', json.dumps(config))
    _write(model_dir / 'model.safetensors', b'weights-bytes-1')
    _write(model_dir / 'tokenizer.json', json.dumps({'version': '1.0'}))
    _write(model_dir / 'tokenizer_config.json', json.dumps({'tokenizer_class': 'Fake'}))
    _write(model_dir / 'special_tokens_map.json', json.dumps({'pad_token': '<pad>'}))
    _write(model_dir / 'generation_config.json', json.dumps({'max_new_tokens': 8}))
    return model_dir


def _make_fake_adapter_dir(root):
    adapter_dir = root / 'fake_adapter'
    _write(adapter_dir / 'adapter_config.json', json.dumps({'lora_layers': 4}))
    _write(adapter_dir / 'adapters.safetensors', b'adapter-weights-bytes')
    return adapter_dir


class TestGatherModelIdentity(unittest.TestCase):
    def test_local_model_identity_hashes_config_weights_and_tokenizer_assets(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = _make_fake_model_dir(Path(tmpdir))
            identity = gather_model_identity(str(model_dir))
            expected_config_sha256 = _sha256((model_dir / 'config.json').read_bytes())

        self.assertEqual(identity['model_path'], str(model_dir))
        self.assertIsNone(identity['adapter_path'])
        self.assertIn('mlx_version', identity)
        self.assertIn('mlx_lm_version', identity)

        self.assertEqual(identity['architectures'], ['FakeForCausalLM'])
        self.assertEqual(identity['model_type'], 'fake')
        self.assertEqual(identity['declared_hidden_size'], 64)
        self.assertEqual(identity['declared_num_hidden_layers'], 2)
        self.assertEqual(identity['declared_vocab_size'], 1000)
        self.assertEqual(identity['quantization'], {'bits': 4})
        self.assertEqual(identity['config_sha256'], expected_config_sha256)

        weights = {w['filename']: w for w in identity['weights_files']}
        self.assertIn('model.safetensors', weights)
        self.assertEqual(weights['model.safetensors']['size_bytes'], len(b'weights-bytes-1'))
        self.assertEqual(
            weights['model.safetensors']['sha256'], _sha256(b'weights-bytes-1'),
        )

        tokenizer_names = {a['filename'] for a in identity['tokenizer_assets']}
        self.assertEqual(
            tokenizer_names,
            {'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'generation_config.json'},
        )
        for asset in identity['tokenizer_assets']:
            self.assertIn('sha256', asset)
            self.assertIn('size_bytes', asset)

    def test_local_model_missing_config_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / 'no_config_model'
            _write(model_dir / 'model.safetensors', b'x')
            with self.assertRaises(ValueError):
                gather_model_identity(str(model_dir))

    def test_local_model_missing_weights_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = Path(tmpdir) / 'no_weights_model'
            _write(model_dir / 'config.json', json.dumps({'model_type': 'fake'}))
            with self.assertRaises(ValueError):
                gather_model_identity(str(model_dir))

    def test_non_local_model_path_limited_identity_no_exception(self):
        identity = gather_model_identity('some-org/some-hf-repo-id-not-on-disk')
        self.assertIsNone(identity['config_sha256'])
        self.assertEqual(identity['weights_files'], [])
        self.assertIn('note', identity)

    def test_adapter_identity_hashes_config_and_every_weight_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            adapter_dir = _make_fake_adapter_dir(Path(tmpdir))
            identity = gather_adapter_identity(str(adapter_dir))

        self.assertEqual(identity['adapter_config'], {'lora_layers': 4})
        self.assertEqual(len(identity['weight_files']), 1)
        self.assertEqual(identity['weight_files'][0]['filename'], 'adapters.safetensors')
        self.assertEqual(
            identity['file_hashes_sha256']['adapters.safetensors'],
            _sha256(b'adapter-weights-bytes'),
        )
        self.assertIn('adapter_config.json', identity['file_hashes_sha256'])

    def test_adapter_missing_config_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            adapter_dir = Path(tmpdir) / 'bad_adapter'
            _write(adapter_dir / 'adapters.safetensors', b'x')
            with self.assertRaises(ValueError):
                gather_adapter_identity(str(adapter_dir))

    def test_adapter_missing_weights_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            adapter_dir = Path(tmpdir) / 'bad_adapter2'
            _write(adapter_dir / 'adapter_config.json', json.dumps({'lora_layers': 4}))
            with self.assertRaises(ValueError):
                gather_adapter_identity(str(adapter_dir))

    def test_adapter_uses_packaged_directory_not_single_numbered_file(self):
        # A run directory with only a numbered checkpoint file (no packaged
        # adapters.safetensors) must still be picked up via the *.safetensors
        # glob -- but a directory with NEITHER a canonical nor a numbered
        # file present fails closed.
        with tempfile.TemporaryDirectory() as tmpdir:
            adapter_dir = Path(tmpdir) / 'run_adapter'
            _write(adapter_dir / 'adapter_config.json', json.dumps({'lora_layers': 4}))
            _write(adapter_dir / '0000100_adapters.safetensors', b'numbered-checkpoint-bytes')
            identity = gather_adapter_identity(str(adapter_dir))
            self.assertIn('0000100_adapters.safetensors', identity['file_hashes_sha256'])

    def test_model_identity_includes_nested_adapter_identity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = _make_fake_model_dir(Path(tmpdir))
            adapter_dir = _make_fake_adapter_dir(Path(tmpdir))
            identity = gather_model_identity(str(model_dir), str(adapter_dir))
        self.assertIn('adapter_identity', identity)
        self.assertEqual(identity['adapter_identity']['adapter_config'], {'lora_layers': 4})


class TestGatherCodeIdentity(unittest.TestCase):
    def test_non_repo_directory_reports_repository_false(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            identity = gather_code_identity(repo_root=tmpdir)
        self.assertEqual(identity, {'repository': False, 'commit': None, 'dirty': None})

    def test_never_initializes_git_in_non_repo_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            gather_code_identity(repo_root=tmpdir)
            self.assertFalse((Path(tmpdir) / '.git').exists())

    def test_inside_initialized_repo_reports_commit_and_dirty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            subprocess.run(['git', 'init', '-q'], cwd=tmpdir, check=True)
            subprocess.run(['git', 'config', 'user.email', 'a@b.com'], cwd=tmpdir, check=True)
            subprocess.run(['git', 'config', 'user.name', 'a'], cwd=tmpdir, check=True)
            (Path(tmpdir) / 'f.txt').write_text('hello')
            subprocess.run(['git', 'add', 'f.txt'], cwd=tmpdir, check=True)
            subprocess.run(['git', 'commit', '-q', '-m', 'init'], cwd=tmpdir, check=True)

            clean_identity = gather_code_identity(repo_root=tmpdir)
            self.assertTrue(clean_identity['repository'])
            self.assertIsNotNone(clean_identity['commit'])
            self.assertFalse(clean_identity['dirty'])

            (Path(tmpdir) / 'f.txt').write_text('dirty now')
            dirty_identity = gather_code_identity(repo_root=tmpdir)
            self.assertTrue(dirty_identity['dirty'])
            self.assertEqual(dirty_identity['commit'], clean_identity['commit'])


class TestGatherFeedbackMatrixIdentity(unittest.TestCase):
    def setUp(self):
        self.lexicon = Lexicon(
            solutions=['abcde', 'fghij'],
            allowed_guesses=['abcde', 'fghij', 'klmno'],
        )

    def _build_and_save(self, tmpdir):
        matrix = FeedbackMatrix(
            self.lexicon.sorted_guesses(), self.lexicon.sorted_solutions(), use_numpy=True,
        )
        cache_path = Path(tmpdir) / 'matrix.json'
        matrix.save(cache_path)
        return cache_path

    def test_identity_matches_loaded_matrix_and_lexicon(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = self._build_and_save(tmpdir)
            loaded = FeedbackMatrix.load(cache_path)
            identity = gather_feedback_matrix_identity(loaded, cache_path, self.lexicon)

        self.assertEqual(identity['schema_version'], 2)
        self.assertIn('npy_raw_sha256', identity)
        self.assertIn('matrix_content_sha256', identity)
        self.assertEqual(len(identity['metadata_sha256']), 64)
        self.assertEqual(len(identity['npy_raw_sha256']), 64)

    def test_tampered_metadata_matrix_sha_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = self._build_and_save(tmpdir)
            loaded = FeedbackMatrix.load(cache_path)

            data = json.loads(cache_path.read_text())
            data['matrix_sha256'] = 'deadbeef' * 8
            cache_path.write_text(json.dumps(data))

            with self.assertRaises(ValueError):
                gather_feedback_matrix_identity(loaded, cache_path, self.lexicon)

    def test_tampered_lexicon_hash_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = self._build_and_save(tmpdir)
            loaded = FeedbackMatrix.load(cache_path)

            data = json.loads(cache_path.read_text())
            data['lexicon_hash'] = 'deadbeef' * 8
            cache_path.write_text(json.dumps(data))

            with self.assertRaises(ValueError):
                gather_feedback_matrix_identity(loaded, cache_path, self.lexicon)

    def test_mismatch_with_current_lexicon_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = self._build_and_save(tmpdir)
            loaded = FeedbackMatrix.load(cache_path)

            other_lexicon = Lexicon(
                solutions=['abcde'], allowed_guesses=['abcde', 'klmno'],
            )
            with self.assertRaises(ValueError):
                gather_feedback_matrix_identity(loaded, cache_path, other_lexicon)

    def test_missing_npy_file_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = self._build_and_save(tmpdir)
            loaded = FeedbackMatrix.load(cache_path)
            npy_path = cache_path.with_suffix('.npy')
            npy_path.unlink()

            with self.assertRaises(ValueError):
                gather_feedback_matrix_identity(loaded, cache_path, self.lexicon)

    def test_dict_backed_cache_unsupported_for_identity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            matrix = FeedbackMatrix(
                self.lexicon.sorted_guesses(), self.lexicon.sorted_solutions(), use_numpy=False,
            )
            cache_path = Path(tmpdir) / 'matrix_dict.json'
            matrix.save(cache_path)
            loaded = FeedbackMatrix.load(cache_path)

            with self.assertRaises(ValueError):
                gather_feedback_matrix_identity(loaded, cache_path, self.lexicon)


class TestEvaluateModelRefactorCompatibility(unittest.TestCase):
    def test_evaluate_model_script_imports_shared_identity_module(self):
        script_src = (REPO_ROOT / 'scripts' / 'evaluate_model.py').read_text()
        self.assertIn('from wordle_lm.identity import gather_model_identity', script_src)
        self.assertNotIn('def gather_model_identity(', script_src)

    def test_evaluate_model_gather_model_identity_matches_shared_module(self):
        sys.path.insert(0, str(REPO_ROOT / 'scripts'))
        import importlib
        evaluate_model = importlib.import_module('evaluate_model')
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = _make_fake_model_dir(Path(tmpdir))
            identity_a = evaluate_model.gather_model_identity(str(model_dir), None)
            identity_b = gather_model_identity(str(model_dir), None)
        # mlx/mlx_lm version fields depend on wall-clock-stable installed
        # packages; everything else must match exactly.
        identity_a.pop('mlx_version', None)
        identity_b.pop('mlx_version', None)
        identity_a.pop('mlx_lm_version', None)
        identity_b.pop('mlx_lm_version', None)
        self.assertEqual(identity_a, identity_b)


if __name__ == '__main__':
    unittest.main()
