import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile
import hashlib
import nbformat
from mnist_ft.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_prepare_cli_import(config, tmp_path):
    destination = tmp_path / "copied.npz"
    main(
        [
            "prepare",
            "--set",
            f"data.import_npz={config['data']['path']}",
            "--set",
            f"data.path={destination}",
            "--set",
            "threads=1",
        ]
    )
    assert destination.read_bytes() == Path(config["data"]["path"]).read_bytes()
    assert destination.with_suffix(".png").exists()
    assert json.loads(destination.with_suffix(".json").read_text())["corrupted_count"] == 240


def test_kaggle_notebooks_are_valid_entrypoints():
    paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(paths) == 4
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(path), "exec")
                assert cell.execution_count is None and not cell.outputs


def test_export_checksums_can_be_repeated(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "file.txt").write_text("measured data")
    for i in range(2):
        archive = tmp_path / f"export{i}.zip"
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/export_artifacts.py"), str(root), str(archive)], check=True
        )
        with ZipFile(archive) as z:
            hashes = json.loads(z.read("artifacts/SHA256SUMS.json"))
            assert hashes == {"file.txt": hashlib.sha256(z.read("artifacts/file.txt")).hexdigest()}
