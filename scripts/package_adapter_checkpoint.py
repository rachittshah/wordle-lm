#!/usr/bin/env python3
"""
Package a single numbered LoRA/QLoRA checkpoint from a training run's
adapter directory into a fresh, self-contained checkpoint directory.

Given a run adapter directory (e.g. artifacts/adapters/<run>) containing
adapter_config.json and step-numbered *_adapters.safetensors files, this
copies adapter_config.json plus the selected step's safetensors file
(renamed to the canonical adapters.safetensors) into a new output
directory, alongside a manifest.json recording source/destination
SHA256 + sizes and the packaged step. Never mutates the source run
directory. Fails closed (raises, writes nothing) on any missing file,
malformed config, or an output directory that already exists/is
non-empty.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

STEP_FILENAME_TEMPLATE = "{step:07d}_adapters.safetensors"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def file_record(path):
    return {
        'path': str(path),
        'sha256': sha256_file(path),
        'size_bytes': path.stat().st_size,
    }


def package_checkpoint(run_dir, step, output_dir):
    """
    Validate and copy a numbered checkpoint from run_dir into output_dir.

    Returns the manifest dict that was written to output_dir/manifest.json.
    Raises ValueError/FileNotFoundError/FileExistsError on any validation
    failure; writes nothing to output_dir in that case.
    """
    run_dir = Path(run_dir)
    output_dir = Path(output_dir)

    if not isinstance(step, int) or step <= 0:
        raise ValueError(f"step must be a positive integer, got {step!r}")

    config_src = run_dir / 'adapter_config.json'
    if not config_src.is_file():
        raise FileNotFoundError(f"adapter_config.json not found: {config_src}")

    try:
        config = json.loads(config_src.read_text())
    except json.JSONDecodeError as e:
        raise ValueError(f"adapter_config.json is not valid JSON: {config_src}") from e
    if not isinstance(config, dict) or not config:
        raise ValueError(f"adapter_config.json did not parse to a non-empty object: {config_src}")

    weights_src = run_dir / STEP_FILENAME_TEMPLATE.format(step=step)
    if not weights_src.is_file():
        raise FileNotFoundError(f"Checkpoint safetensors not found for step {step}: {weights_src}")
    if weights_src.stat().st_size == 0:
        raise ValueError(f"Checkpoint safetensors is empty: {weights_src}")

    if output_dir.exists():
        if any(output_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite non-empty output directory: {output_dir}"
            )
    output_dir.mkdir(parents=True, exist_ok=True)

    config_dst = output_dir / 'adapter_config.json'
    weights_dst = output_dir / 'adapters.safetensors'

    shutil.copy2(config_src, config_dst)
    shutil.copy2(weights_src, weights_dst)

    # Fail closed if the copy silently produced a mismatched file (e.g.
    # truncated write, filesystem race) rather than shipping a corrupt
    # checkpoint.
    src_weights_hash = sha256_file(weights_src)
    dst_weights_hash = sha256_file(weights_dst)
    if src_weights_hash != dst_weights_hash:
        raise ValueError(
            "Post-copy safetensors hash mismatch: "
            f"source={src_weights_hash} dest={dst_weights_hash}"
        )
    src_config_hash = sha256_file(config_src)
    dst_config_hash = sha256_file(config_dst)
    if src_config_hash != dst_config_hash:
        raise ValueError(
            "Post-copy adapter_config.json hash mismatch: "
            f"source={src_config_hash} dest={dst_config_hash}"
        )

    manifest = {
        'run_dir': str(run_dir),
        'step': step,
        'output_dir': str(output_dir),
        'adapter_config': {
            'source': file_record(config_src),
            'destination': file_record(config_dst),
        },
        'adapters_safetensors': {
            'source': file_record(weights_src),
            'destination': file_record(weights_dst),
        },
    }

    manifest_path = output_dir / 'manifest.json'
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    return manifest


def parse_args():
    parser = argparse.ArgumentParser(
        description='Package a numbered adapter checkpoint into a fresh directory'
    )
    parser.add_argument('--run-dir', required=True, help='Source run adapter directory')
    parser.add_argument('--step', required=True, type=int, help='Numbered checkpoint step to package')
    parser.add_argument('--output-dir', required=True, help='Fresh output directory (must not already exist/be non-empty)')
    return parser.parse_args()


def main():
    args = parse_args()
    manifest = package_checkpoint(args.run_dir, args.step, args.output_dir)
    print(f"Packaged step {args.step} from {args.run_dir} -> {args.output_dir}")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
