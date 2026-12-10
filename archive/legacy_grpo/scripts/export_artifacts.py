"""Export generated artifacts and their hashes without notebook inputs or source data."""

import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from mnist_ft.utils import atomic_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    root = args.artifacts.resolve()
    destination = args.destination.resolve()
    if destination.is_relative_to(root):
        raise ValueError("Place export outside the artifacts tree")
    if destination.exists():
        raise FileExistsError(destination)
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and not p.name.endswith(".pending") and p.name != "SHA256SUMS.json"
    )
    if not files:
        raise ValueError("No artifacts to export")
    atomic_json({str(p.relative_to(root)): sha256(p) for p in files}, root / "SHA256SUMS.json")
    with ZipFile(destination, "x", ZIP_DEFLATED) as archive:
        for path in [*files, root / "SHA256SUMS.json"]:
            archive.write(path, str(Path("artifacts") / path.relative_to(root)))
    print(destination)


if __name__ == "__main__":
    main()
