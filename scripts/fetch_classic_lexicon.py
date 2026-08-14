#!/usr/bin/env python3
"""
Fetch and verify classic Wordle lexicons from the alex1770/wordle repository.

This script downloads wordlist_orig_all and wordlist_orig_hidden from a pinned
commit, normalizes them (lowercase, sorted, unique), and verifies cryptographic
hashes and counts match the expected values. Fails closed on any mismatch.
"""

import hashlib
import json
import string
import sys
import urllib.request
from pathlib import Path
from typing import Tuple

_ASCII_LOWERCASE = set(string.ascii_lowercase)

# Pinned repository commit for reproducibility
REPO_COMMIT = "8fd3f1bdf884ff6757c24ad1227dc561fab7787d"
REPO_URL_BASE = "https://raw.githubusercontent.com/alex1770/wordle"

# Source file URLs and their expected SHA256 hashes (as downloaded)
SOURCE_FILES = {
    "wordlist_orig_all": {
        "url": f"{REPO_URL_BASE}/{REPO_COMMIT}/wordlist_orig_all",
        "hash": "fb66d9b47e0dad70e7c6c886cf76a6f453af3aa75003dcfa129c8326938e7c66",
    },
    "wordlist_orig_hidden": {
        "url": f"{REPO_URL_BASE}/{REPO_COMMIT}/wordlist_orig_hidden",
        "hash": "f40e47975cf360ff9febe7d49c8e285054d8fa3fb9644cea575922060951d6ee",
    },
}

# Expected normalized output hashes and counts
EXPECTED_NORMALIZED = {
    "allowed_guesses": {
        "count": 12972,
        "hash": "feacc549249b5dcb43e2799fbbcda14ebc33d55904fb15d043779104e60c1579",
    },
    "solutions": {
        "count": 2315,
        "hash": "f40e47975cf360ff9febe7d49c8e285054d8fa3fb9644cea575922060951d6ee",
    },
}

# License info, pinned to the same commit as SOURCE_FILES for provenance
LICENSE_URL = f"{REPO_URL_BASE}/{REPO_COMMIT}/LICENSE"


def compute_sha256(data: bytes) -> str:
    """Compute SHA256 hash of data."""
    return hashlib.sha256(data).hexdigest()


def download_file(url: str) -> bytes:
    """Download file from URL."""
    with urllib.request.urlopen(url) as response:
        return response.read()


def normalize_wordlist(content: bytes) -> bytes:
    """
    Normalize wordlist: lowercase, strip whitespace, sort, unique.

    Validates each resulting word is *strictly* 5 lowercase ASCII a-z
    characters (via an explicit a-z set check), not Python's str.isalpha(),
    which also accepts non-ASCII letters (e.g. accented characters, other
    scripts) that would otherwise silently pass through as "valid" words.
    """
    lines = content.decode("utf-8").strip().split("\n")
    # Convert to lowercase and filter empty lines
    normalized = [line.strip().lower() for line in lines if line.strip()]
    # Sort and remove duplicates
    normalized = sorted(set(normalized))
    # Validate all are exactly 5 strict lowercase ASCII a-z characters.
    for word in normalized:
        if len(word) != 5 or not set(word).issubset(_ASCII_LOWERCASE):
            raise ValueError(f"Invalid word: {word}")
    return "\n".join(normalized).encode("utf-8") + b"\n"


def fetch_and_verify() -> Tuple[dict, dict]:
    """Fetch, normalize, and verify lexicons. Returns (normalized_data, manifest)."""
    normalized_data = {}
    manifest = {
        "repo": "https://github.com/alex1770/wordle",
        "commit": REPO_COMMIT,
        "license_url": LICENSE_URL,
        "license": "MIT",
        "description": "Classic Wordle lexicons from alex1770/wordle",
    }

    source_info = {}

    # Fetch and verify wordlist_orig_all (allowed guesses)
    print("Fetching wordlist_orig_all...")
    all_content = download_file(SOURCE_FILES["wordlist_orig_all"]["url"])
    all_hash = compute_sha256(all_content)

    if all_hash != SOURCE_FILES["wordlist_orig_all"]["hash"]:
        raise ValueError(
            f"Hash mismatch for wordlist_orig_all: "
            f"expected {SOURCE_FILES['wordlist_orig_all']['hash']}, got {all_hash}"
        )
    print(f"✓ wordlist_orig_all verified: {all_hash}")

    print("Normalizing wordlist_orig_all...")
    normalized_all = normalize_wordlist(all_content)
    normalized_all_hash = compute_sha256(normalized_all)
    normalized_all_count = len(normalized_all.decode("utf-8").strip().split("\n"))

    if (
        normalized_all_hash
        != EXPECTED_NORMALIZED["allowed_guesses"]["hash"]
    ):
        raise ValueError(
            f"Normalized hash mismatch for allowed_guesses: "
            f"expected {EXPECTED_NORMALIZED['allowed_guesses']['hash']}, "
            f"got {normalized_all_hash}"
        )

    if (
        normalized_all_count
        != EXPECTED_NORMALIZED["allowed_guesses"]["count"]
    ):
        raise ValueError(
            f"Count mismatch for allowed_guesses: "
            f"expected {EXPECTED_NORMALIZED['allowed_guesses']['count']}, "
            f"got {normalized_all_count}"
        )

    print(
        f"✓ allowed_guesses normalized: {normalized_all_count} words, "
        f"hash {normalized_all_hash}"
    )

    normalized_data["allowed_guesses"] = normalized_all
    source_info["wordlist_orig_all"] = {
        "source_hash": all_hash,
        "normalized_hash": normalized_all_hash,
        "normalized_count": normalized_all_count,
    }

    # Fetch and verify wordlist_orig_hidden (solutions)
    print("Fetching wordlist_orig_hidden...")
    hidden_content = download_file(SOURCE_FILES["wordlist_orig_hidden"]["url"])
    hidden_hash = compute_sha256(hidden_content)

    if hidden_hash != SOURCE_FILES["wordlist_orig_hidden"]["hash"]:
        raise ValueError(
            f"Hash mismatch for wordlist_orig_hidden: "
            f"expected {SOURCE_FILES['wordlist_orig_hidden']['hash']}, got {hidden_hash}"
        )
    print(f"✓ wordlist_orig_hidden verified: {hidden_hash}")

    print("Normalizing wordlist_orig_hidden...")
    normalized_hidden = normalize_wordlist(hidden_content)
    normalized_hidden_hash = compute_sha256(normalized_hidden)
    normalized_hidden_count = len(
        normalized_hidden.decode("utf-8").strip().split("\n")
    )

    if (
        normalized_hidden_hash
        != EXPECTED_NORMALIZED["solutions"]["hash"]
    ):
        raise ValueError(
            f"Normalized hash mismatch for solutions: "
            f"expected {EXPECTED_NORMALIZED['solutions']['hash']}, "
            f"got {normalized_hidden_hash}"
        )

    if (
        normalized_hidden_count
        != EXPECTED_NORMALIZED["solutions"]["count"]
    ):
        raise ValueError(
            f"Count mismatch for solutions: "
            f"expected {EXPECTED_NORMALIZED['solutions']['count']}, "
            f"got {normalized_hidden_count}"
        )

    print(
        f"✓ solutions normalized: {normalized_hidden_count} words, "
        f"hash {normalized_hidden_hash}"
    )

    normalized_data["solutions"] = normalized_hidden
    source_info["wordlist_orig_hidden"] = {
        "source_hash": hidden_hash,
        "normalized_hash": normalized_hidden_hash,
        "normalized_count": normalized_hidden_count,
    }

    # Verify all solutions are in allowed guesses
    print("Verifying all solutions are in allowed_guesses...")
    allowed_set = set(
        normalized_all.decode("utf-8").strip().split("\n")
    )
    solutions_set = set(
        normalized_hidden.decode("utf-8").strip().split("\n")
    )

    missing = solutions_set - allowed_set
    if missing:
        raise ValueError(
            f"Solutions not in allowed_guesses: {missing}"
        )
    print("✓ All solutions are in allowed_guesses")

    manifest["source_files"] = source_info
    manifest["normalized"] = {
        "allowed_guesses": {
            "hash": normalized_all_hash,
            "count": normalized_all_count,
        },
        "solutions": {
            "hash": normalized_hidden_hash,
            "count": normalized_hidden_count,
        },
    }

    return normalized_data, manifest


def write_outputs(
    normalized_data: dict,
    manifest: dict,
    output_dir: Path = None,
) -> None:
    """Write normalized data and manifest to disk."""
    if output_dir is None:
        output_dir = Path(__file__).parent.parent / "data" / "classic"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Write allowed_guesses.txt
    guesses_path = output_dir / "allowed_guesses.txt"
    guesses_path.write_bytes(normalized_data["allowed_guesses"])
    print(f"✓ Wrote {guesses_path}")

    # Write solutions.txt
    solutions_path = output_dir / "solutions.txt"
    solutions_path.write_bytes(normalized_data["solutions"])
    print(f"✓ Wrote {solutions_path}")

    # Write source_manifest.json
    manifest_path = output_dir / "source_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"✓ Wrote {manifest_path}")


def main():
    """Main entry point."""
    try:
        print("Fetching and verifying classic Wordle lexicons...")
        normalized_data, manifest = fetch_and_verify()
        write_outputs(normalized_data, manifest)
        print("\n✓ All checks passed!")
        return 0
    except Exception as e:
        print(f"\n✗ Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
