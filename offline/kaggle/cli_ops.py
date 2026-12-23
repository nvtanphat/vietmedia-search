"""Kaggle run validation, submission, output integrity verification, and collection."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path: Path, value: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_run(run: Path | str) -> tuple[Path, dict[str, Any]]:
    """Verify prepared Kaggle run directory metadata and hashes before push/collect."""
    run = Path(run).resolve()
    spec = load(run / "run.json")
    meta = load(run / "kernel-metadata.json")
    if meta.get("is_private") is not True or meta.get("code_file") != "entrypoint.py":
        raise ValueError("Kernel must be private with expected entrypoint")
    for file, key in (("entrypoint.py", "entrypoint_sha256"), ("kernel-metadata.json", "metadata_sha256")):
        if sha((run / file).read_bytes()) != spec[key]:
            raise ValueError(f"{file} modified after prepare; generate new run")
    if meta["id"] != spec["kernel"] or not meta["id"].endswith("-" + spec["run_id"]):
        raise ValueError("Run identity mismatch")
    return run, spec


def command(args: list[str], dry: bool = False) -> None:
    """Invoke the local Kaggle CLI without logging credentials or environment."""
    exe = shutil.which("kaggle")
    if dry:
        print(json.dumps(["kaggle", *args], ensure_ascii=False))
        return
    if not exe:
        raise RuntimeError("Kaggle CLI not installed. Install requirements-kaggle-cli.txt")
    subprocess.run([exe, *args], check=True)


def submit(run: Path | str, timeout: int, dry: bool = False) -> None:
    """Submit a prepared run once, guarded by an exclusive submission marker."""
    run, spec = validate_run(run)
    marker = run / "submission.json"
    argv = ["kernels", "push", "-p", str(run), "--timeout", str(timeout)]
    if spec["device"] == "t4":
        argv += ["--accelerator", "NvidiaTeslaT4"]
    if dry:
        command(argv, dry=True)
        return
    if not shutil.which("kaggle"):
        raise RuntimeError("Install Kaggle CLI before submitting")
    try:
        with marker.open("x", encoding="utf-8") as f:
            json.dump({"state": "attempted", "kernel": spec["kernel"]}, f)
    except FileExistsError as exc:
        raise ValueError("Submission already attempted. Check status; do not push again.") from exc
    try:
        command(argv)
    except BaseException:
        dump(marker, {"state": "unknown_or_failed", "kernel": spec["kernel"]})
        raise
    dump(marker, {"state": "accepted_cli", "kernel": spec["kernel"]})


def ref(run: Path | str, version: int | None) -> str:
    """Build `<owner>/<slug>[/<version>]` Kaggle kernel reference."""
    _, spec = validate_run(run)
    if version is not None and version < 1:
        raise ValueError("Version must be positive")
    return str(spec["kernel"]) + (f"/{version}" if version is not None else "")


def validate_output(folder: Path | str, spec: dict[str, Any]) -> dict[str, Any]:
    """Validate downloaded artifact manifest, SUCCESS marker, path safety, and SHA-256 digests."""
    folder = Path(folder).resolve()
    candidates = list(folder.rglob("manifest.json"))
    if len(candidates) != 1:
        raise ValueError("Expected exactly one run manifest")
    mp = candidates[0]
    if mp.is_symlink():
        raise ValueError("Symlink manifest rejected")
    base = mp.parent
    m = load(mp)
    if (
        m.get("schema_version") not in (1, 2)
        or m.get("run_id") != spec["run_id"]
        or m.get("source_sha256") != spec["source_sha256"]
        or m.get("stage") != spec["stage"]
    ):
        raise ValueError("Wrong run/source/stage or unsupported manifest schema")
    success = base / "SUCCESS"
    if success.is_symlink() or success.read_text(encoding="utf-8").strip() != spec["run_id"]:
        raise ValueError("Missing or wrong SUCCESS marker")
    files = m.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Manifest must include nonempty files map")
    for name, digest in files.items():
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or "\\" in name:
            raise ValueError("Unsafe artifact path")
        f = base.joinpath(*rel.parts)
        if not f.resolve().is_relative_to(base.resolve()) or f.is_symlink():
            raise ValueError("Unsafe artifact")
        if not f.is_file() or file_sha(f) != digest:
            raise ValueError(f"Missing or corrupted artifact: {name}")
    if spec["stage"] == "infra-smoke" and (
        "smoke_report.json" not in files or load(base / "smoke_report.json").get("not_benchmark") is not True
    ):
        raise ValueError("Not a valid infrastructure smoke report")
    return m


def collect(run: Path | str, version: int | None, dest: Path | None, dry: bool = False) -> None:
    """Download and integrity-verify Kaggle kernel outputs into a new destination directory."""
    run, spec = validate_run(run)
    dest_path = Path(dest or run / "output").resolve()
    if dest_path.exists():
        raise ValueError("Destination must be new; no overwrite")
    if dry:
        command(["kernels", "output", ref(run, version), "-p", str(dest_path)], True)
        return
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".download-", dir=dest_path.parent))
    try:
        command(["kernels", "output", ref(run, version), "-p", str(temp)])
        validate_output(temp, spec)
        temp.rename(dest_path)
        print(f"Verified artifact round-trip: {dest_path} (NOT AI quality gate)")
    except BaseException:
        print(f"Unverified partial output retained: {temp}", file=sys.stderr)
        raise
