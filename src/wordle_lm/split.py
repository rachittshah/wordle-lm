import json
import hashlib
from pathlib import Path
from collections import defaultdict


def group_by_target(trajectories):
    """
    Group trajectories by target word.

    Args:
        trajectories: List of trajectory dicts with 'target' key

    Returns:
        dict {target: [trajectory, ...]}
    """
    groups = defaultdict(list)
    for traj in trajectories:
        target = traj['target']
        groups[target].append(traj)
    return dict(groups)


def make_stable_split(trajectories, seed=42, train_ratio=0.7, val_ratio=0.15):
    """
    Create stable train/validation/test split grouped by target.

    Ensures:
    - No overlap between sets
    - Deterministic grouping by seed, independent of input order
    - No duplicate targets across sets
    - Target-group level split (all trajectories for a target go to one set)

    Args:
        trajectories: List of trajectory dicts
        seed: Random seed for reproducibility
        train_ratio: Fraction for training (default 0.7)
        val_ratio: Fraction for validation (default 0.15)

    Returns:
        dict with keys 'train', 'val', 'test' containing lists of trajectories
    """
    import random

    if not (0 < train_ratio + val_ratio < 1):
        raise ValueError(f"train_ratio + val_ratio must sum to < 1, got {train_ratio + val_ratio}")

    targets = sorted(set(t['target'] for t in trajectories))
    rng = random.Random(seed)
    rng.shuffle(targets)

    n = len(targets)
    train_count = int(n * train_ratio)
    val_count = int(n * val_ratio)

    train_targets = set(targets[:train_count])
    val_targets = set(targets[train_count:train_count + val_count])
    test_targets = set(targets[train_count + val_count:])

    train = [t for t in trajectories if t['target'] in train_targets]
    val = [t for t in trajectories if t['target'] in val_targets]
    test = [t for t in trajectories if t['target'] in test_targets]

    return {
        'train': train,
        'val': val,
        'test': test,
    }


def save_split(split_data, output_dir, seed=42, train_ratio=0.7, val_ratio=0.15):
    """
    Save train/val/test split with manifest.

    Args:
        split_data: dict with 'train', 'val', 'test' keys
        output_dir: Directory to save splits
        seed: Seed used for split
        train_ratio: Train ratio used for split
        val_ratio: Val ratio used for split
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        'seed': seed,
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': 1 - train_ratio - val_ratio,
        'splits': {}
    }

    for split_name, trajectories in split_data.items():
        path = output_dir / f'{split_name}.jsonl'
        with open(path, 'w') as f:
            for traj in trajectories:
                f.write(json.dumps(traj) + '\n')

        data = ''.join(json.dumps(t, sort_keys=True) for t in trajectories)
        sha256 = hashlib.sha256(data.encode()).hexdigest()

        manifest['splits'][split_name] = {
            'count': len(trajectories),
            'path': str(path),
            'sha256': sha256,
        }

    manifest_path = output_dir / 'manifest.json'
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    return manifest


def load_split(output_dir):
    """
    Load train/val/test split from saved files.

    Args:
        output_dir: Directory containing split files

    Returns:
        dict with 'train', 'val', 'test' keys
    """
    output_dir = Path(output_dir)
    split_data = {}

    for split_name in ['train', 'val', 'test']:
        path = output_dir / f'{split_name}.jsonl'
        if not path.exists():
            continue

        trajectories = []
        with open(path, 'r') as f:
            for line in f:
                if line.strip():
                    trajectories.append(json.loads(line))
        split_data[split_name] = trajectories

    return split_data
