"""Verify a restored artifacts tree using its export index."""

import argparse
import json
from pathlib import Path
from mnist_ft.utils import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    args = parser.parse_args()
    root = args.artifacts.resolve()
    checksums = json.loads((root / "SHA256SUMS.json").read_text())
    for relative, expected in checksums.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Unsafe checksum path: {relative}")
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Missing or modified artifact: {relative}")
    print(f"Verified {len(checksums)} artifacts")


if __name__ == "__main__":
    main()
