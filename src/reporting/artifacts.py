"""Full resume and compact scientific archives with verifiable SHA256 indices."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from distributional_rl.runtime.mnist import atomic_json, sha256
from distributional_rl.training.mnist_operations import require_disk


def export_artifacts(c, compact=False):
    root = Path(c.output).resolve()
    name = "mnist_distributional_rl_scientific.zip" if compact else "mnist_distributional_rl_complete.zip"
    destination = root.parent / name
    files = []
    for p in sorted(root.rglob("*")):
        if (
            not p.is_file()
            or p.name.endswith((".pending", ".lock"))
            or p.name == "artifact_manifest.json"
            or ".matplotlib" in p.parts
        ):
            continue
        if compact and ("checkpoints" in p.parts or ".preparation" in p.parts or "recovery" in p.parts):
            continue
        files.append(p)
    manifest = {str(p.relative_to(root)): sha256(p) for p in files}
    require_disk(c, destination.parent, sum(p.stat().st_size for p in files) + 1024**2, "ZIP export")
    atomic_json(
        {
            "kind": "scientific_without_resume_states" if compact else "complete_with_resume",
            "files": manifest,
            "generated_results": True,
            "raw_input_npz_included": False,
        },
        root / "artifact_manifest.json",
    )
    temporary = destination.with_suffix(".zip.pending")
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
            for p in [*files, root / "artifact_manifest.json"]:
                archive.write(p, str(Path("results") / p.relative_to(root)))
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(destination)
    return destination


def export_suite(c):
    """Try both exports independently, retaining reports and any archive that succeeded."""
    results = []
    for compact in (True, False):
        try:
            path = export_artifacts(c, compact=compact)
            results.append(
                {"kind": "compact" if compact else "full", "path": str(path), "status": "complete"}
            )
        except Exception as error:
            results.append(
                {"kind": "compact" if compact else "full", "status": "failed", "error": repr(error)}
            )
    atomic_json(
        {"archives": results, "results_directory_retained": True}, Path(c.output) / "export_status.json"
    )
    print(results, flush=True)
    return results


def verify_archive(path):
    import hashlib
    import json

    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("results/artifact_manifest.json"))
        for name, expected in manifest["files"].items():
            if hashlib.sha256(archive.read("results/" + name)).hexdigest() != expected:
                raise ValueError(f"Archive checksum mismatch: {name}")
    return True
