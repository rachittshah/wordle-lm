"""
Auditable, cryptographic source identity for local models/adapters, feedback
matrix caches, and the running code, shared by scripts/evaluate_model.py and
the DAgger collection pipeline (scripts/collect_dagger.py).

Every identity gathered here that claims to be complete is filesystem-hash
based (SHA-256 of raw bytes) and independently reverifiable. Identity for a
bare network model id with no local snapshot on disk is deliberately NOT
cryptographically complete -- it is limited to path/version strings, and
callers that need full identity for an actual run must require a local
path.
"""
import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path

from .data import sha256_file

# Local tokenizer / chat-template assets recorded (name/size/SHA) when
# present alongside a local model directory.
TOKENIZER_ASSET_NAMES = (
    'tokenizer.json',
    'tokenizer_config.json',
    'tokenizer.model',
    'vocab.json',
    'merges.txt',
    'special_tokens_map.json',
    'added_tokens.json',
    'generation_config.json',
    'chat_template.jinja',
)

WEIGHT_GLOB_PATTERNS = ('*.safetensors', '*.bin', '*.npz')


def _file_record(path):
    return {
        'filename': path.name,
        'size_bytes': path.stat().st_size,
        'sha256': sha256_file(path),
    }


def _collect_weight_files(model_dir):
    weights = []
    seen = set()
    for pattern in WEIGHT_GLOB_PATTERNS:
        for weight_path in sorted(model_dir.glob(pattern)):
            if weight_path.name in seen:
                continue
            seen.add(weight_path.name)
            weights.append(_file_record(weight_path))
    return weights


def _collect_tokenizer_assets(model_dir):
    assets = []
    for name in TOKENIZER_ASSET_NAMES:
        candidate = model_dir / name
        if candidate.is_file():
            assets.append(_file_record(candidate))
    return assets


def gather_mlx_versions():
    """Public: installed mlx/mlx-lm package versions (None if not installed)."""
    versions = {}
    for pkg, key in (('mlx', 'mlx_version'), ('mlx-lm', 'mlx_lm_version')):
        try:
            versions[key] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = None
    return versions


def gather_adapter_identity(adapter_path):
    """
    Auditable local adapter identity: parsed+hashed adapter_config.json plus
    every adapter weight file's name/size/SHA-256, from the packaged adapter
    DIRECTORY (see scripts/package_adapter_checkpoint.py), never a single
    numbered checkpoint file.

    Fails closed (ValueError) if `adapter_path` is a local directory but
    adapter_config.json or any *.safetensors weight file is absent.
    """
    adapter_dir = Path(adapter_path)
    identity = {'adapter_path': str(adapter_path)}

    if not adapter_dir.is_dir():
        identity['note'] = (
            'adapter_path is not a local directory; identity limited to path only '
            '(NOT cryptographically complete)'
        )
        identity['adapter_config'] = None
        identity['adapter_config_sha256'] = None
        identity['weight_files'] = []
        identity['file_hashes_sha256'] = {}
        return identity

    config_path = adapter_dir / 'adapter_config.json'
    if not config_path.is_file():
        raise ValueError(f"Local adapter path is missing required adapter_config.json: {adapter_dir}")

    identity['adapter_config'] = json.loads(config_path.read_text())
    identity['adapter_config_sha256'] = sha256_file(config_path)

    weight_files = sorted(adapter_dir.glob('*.safetensors'))
    if not weight_files:
        raise ValueError(
            f"Local adapter path has no *.safetensors weight files (packaged adapter "
            f"directory required, not a single numbered checkpoint file): {adapter_dir}"
        )
    identity['weight_files'] = [_file_record(p) for p in weight_files]

    file_hashes = {config_path.name: identity['adapter_config_sha256']}
    for record in identity['weight_files']:
        file_hashes[record['filename']] = record['sha256']
    identity['file_hashes_sha256'] = file_hashes

    return identity


def gather_model_identity(model_path, adapter_path=None):
    """
    Auditable local model identity: path, config.json SHA-256 and selected
    declared architecture fields, every base weight file's name/size/SHA,
    local tokenizer/chat-template asset name/size/SHA when present, and
    installed mlx/mlx-lm versions. Adapter identity (see
    `gather_adapter_identity`) is nested under 'adapter_identity' when
    `adapter_path` is given.

    Fails closed (ValueError) if `model_path` is a local directory but
    config.json is missing or no weight file is present. If `model_path` is
    not a local directory (e.g. a bare HF repo id with no local snapshot),
    identity is limited to path/version strings only -- NOT cryptographically
    complete; callers must require a local path for full identity on an
    actual run.
    """
    identity = {
        'model_path': str(model_path),
        'adapter_path': str(adapter_path) if adapter_path else None,
    }
    identity.update(gather_mlx_versions())

    model_dir = Path(model_path)
    if model_dir.is_dir():
        config_path = model_dir / 'config.json'
        if not config_path.is_file():
            raise ValueError(f"Local model path is missing required config.json: {model_dir}")
        config = json.loads(config_path.read_text())
        identity['config_sha256'] = sha256_file(config_path)
        identity['architectures'] = config.get('architectures')
        identity['model_type'] = config.get('model_type')
        identity['declared_hidden_size'] = config.get('hidden_size')
        identity['declared_num_hidden_layers'] = config.get('num_hidden_layers')
        identity['declared_vocab_size'] = config.get('vocab_size')
        identity['quantization'] = config.get('quantization')
        identity['stated_param_range'] = '350M (per LiquidAI/LFM2.5-350M model name)'

        weights = _collect_weight_files(model_dir)
        if not weights:
            raise ValueError(
                f"Local model path has no weight files (*.safetensors/*.bin/*.npz): {model_dir}"
            )
        identity['weights_files'] = weights
        identity['tokenizer_assets'] = _collect_tokenizer_assets(model_dir)
    else:
        identity['config_sha256'] = None
        identity['weights_files'] = []
        identity['tokenizer_assets'] = []
        identity['note'] = (
            'model_path is not a local directory; identity limited to path/versions only '
            '(NOT cryptographically complete -- a local snapshot is required for full identity)'
        )

    if adapter_path:
        identity['adapter_identity'] = gather_adapter_identity(adapter_path)

    return identity


def gather_code_identity(repo_root=None):
    """
    Read-only git identity query (never initializes or mutates a git repo).

    Returns {'repository': True, 'commit': <sha>, 'dirty': <bool>} when
    `repo_root` (default: the repository containing this package) is inside
    a Git work tree, else {'repository': False, 'commit': None, 'dirty': None}.
    """
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent.parent
    repo_root = Path(repo_root)

    def _run(args):
        return subprocess.run(
            ['git'] + args, cwd=str(repo_root), capture_output=True, text=True,
        )

    try:
        check = _run(['rev-parse', '--is-inside-work-tree'])
    except FileNotFoundError:
        return {'repository': False, 'commit': None, 'dirty': None}

    if check.returncode != 0 or check.stdout.strip() != 'true':
        return {'repository': False, 'commit': None, 'dirty': None}

    commit = _run(['rev-parse', 'HEAD'])
    status = _run(['status', '--porcelain'])
    return {
        'repository': True,
        'commit': commit.stdout.strip() if commit.returncode == 0 else None,
        'dirty': bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def gather_feedback_matrix_identity(matrix, matrix_cache_path, lexicon):
    """
    Auditable identity for a loaded `FeedbackMatrix` cache: metadata JSON raw
    SHA-256, schema version, lexicon/internal matrix hashes, the referenced
    .npy file's path/name/raw SHA-256, the matrix-content SHA-256 recorded in
    the metadata, and shape/dtype -- all independently reverified to agree
    with the already-loaded `matrix` object and the current `lexicon`.

    Fails closed (ValueError) on any tampering/mismatch, or if the cache is
    not numpy-backed with a referenced .npy file (the only format used for
    real collection).
    """
    import numpy as np
    from .patterns import SCHEMA_VERSION

    path = Path(matrix_cache_path)
    if not path.exists():
        raise ValueError(f"Feedback matrix cache metadata not found: {path}")

    raw_bytes = path.read_bytes()
    metadata_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    metadata = json.loads(raw_bytes)

    if metadata.get('schema_version') != SCHEMA_VERSION:
        raise ValueError(
            f"Feedback matrix cache schema_version mismatch: expected {SCHEMA_VERSION}, "
            f"got {metadata.get('schema_version')!r}"
        )

    if not metadata.get('use_numpy') or 'matrix_file' not in metadata:
        raise ValueError(
            "Feedback matrix identity requires a numpy-backed cache with a referenced "
            ".npy matrix file (the pure-Python dict format is not supported for identity "
            "binding)"
        )

    npy_path = path.parent / metadata['matrix_file']
    if not npy_path.exists():
        raise ValueError(f"Referenced feedback matrix .npy file not found: {npy_path}")
    npy_raw_sha256 = sha256_file(npy_path)

    current_lexicon_hash = hashlib.sha256(
        '|'.join([
            ','.join(lexicon.sorted_guesses()),
            ','.join(lexicon.sorted_solutions()),
        ]).encode()
    ).hexdigest()

    mismatches = []
    if metadata.get('lexicon_hash') != current_lexicon_hash:
        mismatches.append('metadata.lexicon_hash vs current Lexicon')
    if getattr(matrix, 'lexicon_hash', None) != current_lexicon_hash:
        mismatches.append('loaded matrix.lexicon_hash vs current Lexicon')
    if metadata.get('lexicon_hash') != getattr(matrix, 'lexicon_hash', None):
        mismatches.append('metadata.lexicon_hash vs loaded matrix.lexicon_hash')

    actual_matrix_sha256 = hashlib.sha256(np.asarray(matrix.matrix).tobytes()).hexdigest()
    if metadata.get('matrix_sha256') != actual_matrix_sha256:
        mismatches.append('metadata.matrix_sha256 vs loaded matrix contents')

    if list(matrix.matrix.shape) != metadata.get('shape'):
        mismatches.append('metadata.shape vs loaded matrix.shape')
    if str(matrix.matrix.dtype) != metadata.get('dtype'):
        mismatches.append('metadata.dtype vs loaded matrix.dtype')

    if mismatches:
        raise ValueError(
            f"Feedback matrix identity verification failed (fail-closed): {mismatches}"
        )

    return {
        'metadata_path': str(path),
        'metadata_sha256': metadata_sha256,
        'schema_version': metadata['schema_version'],
        'lexicon_hash': metadata['lexicon_hash'],
        'allowed_guesses_sha256': metadata.get('allowed_guesses_sha256'),
        'solutions_sha256': metadata.get('solutions_sha256'),
        'npy_path': str(npy_path),
        'npy_filename': metadata['matrix_file'],
        'npy_raw_sha256': npy_raw_sha256,
        'matrix_content_sha256': metadata['matrix_sha256'],
        'shape': metadata['shape'],
        'dtype': metadata['dtype'],
    }
