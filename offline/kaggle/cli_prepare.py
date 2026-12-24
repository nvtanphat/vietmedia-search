"""Preparation and resume artifact builders for Kaggle CLI runs."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

from .cli_ops import build_env_lines, build_wrapper_source, dump, load, ref_slug, sha


def build_core_bootstrap(root: Path) -> tuple[str, str]:
    """Package the deterministic core bundle and return its SHA-256 and bootstrap snippet."""
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import base64

    from offline.kaggle.package_core import build_core_bundle

    with tempfile.TemporaryDirectory() as td:
        bundle_dir = Path(td)
        b_manifest = build_core_bundle(bundle_dir)
        bundle_bytes = (bundle_dir / b_manifest["bundle_file"]).read_bytes()
        core_bundle_sha = str(b_manifest["bundle_sha256"])
        bootstrap = (
            "import io, sys, tempfile, zipfile\n"
            f"os.environ['VMS_CORE_SHA256'] = {core_bundle_sha!r}\n"
            f"_core_bytes = base64.b64decode({base64.b64encode(bundle_bytes).decode()!r})\n"
            "assert hashlib.sha256(_core_bytes).hexdigest() == os.environ['VMS_CORE_SHA256'], 'Core bundle SHA mismatch'\n"
            "_core_dir = tempfile.mkdtemp(prefix='vms_core_')\n"
            "with zipfile.ZipFile(io.BytesIO(_core_bytes)) as _zf:\n"
            "    _zf.extractall(_core_dir)\n"
            "os.environ['VMS_CORE_DIR'] = _core_dir\n"
            "sys.path.insert(0, _core_dir)\n"
        )
    return core_bundle_sha, bootstrap


def resolve_prepare_entrypoint(
    catalog: Path, root: Path, stage: str, entrypoint: Path | None, *, load_fn: Any = load
) -> Path:
    """Resolve and validate the stage Python entrypoint script."""
    spec = load_fn(catalog)["stages"][stage]
    if entrypoint is None:
        if spec["state"] != "implemented":
            raise ValueError(f"{stage} is PLANNED. Implement AI stage first, then pass --entrypoint explicitly.")
        ep = root / spec["entrypoint"]
    else:
        ep = Path(entrypoint)
        if stage == "infra-smoke":
            raise ValueError("infra-smoke must use the built-in infrastructure-only script")
    if ep.suffix != ".py" or not ep.is_file():
        raise ValueError("Explicit entrypoint must be an existing Python script")
    return ep


def write_run_json(
    run: Path,
    root: Path,
    run_id: str,
    stage: str,
    kernel_id: str,
    device: str,
    ep: Path,
    extra_env: dict[str, str] | None,
    shas: tuple[str, str | None],
    resume_from: dict[str, Any] | None,
) -> None:
    """Write deterministic run.json manifest for a prepared Kaggle run."""
    source_sha, core_bundle_sha = shas
    ep_resolved = ep.resolve()
    ep_rec = (
        ep_resolved.relative_to(root.resolve()).as_posix()
        if ep_resolved.is_relative_to(root.resolve())
        else str(ep_resolved)
    )
    dump(
        run / "run.json",
        {
            "schema_version": 1,
            "run_id": run_id,
            "stage": stage,
            "kernel": kernel_id,
            "device": device,
            "entrypoint_path": ep_rec,
            "extra_env": dict(sorted((extra_env or {}).items())),
            "source_sha256": source_sha,
            "core_bundle_sha256": core_bundle_sha,
            "entrypoint_sha256": sha((run / "entrypoint.py").read_bytes()),
            "metadata_sha256": sha((run / "kernel-metadata.json").read_bytes()),
            **(resume_from or {}),
        },
    )


def write_prepare_artifacts(
    run: Path,
    root: Path,
    template: Path,
    run_id: str,
    stage: str,
    owner: str,
    device: str,
    internet: bool,
    dataset_sources: Any,
    kernel_sources: Any,
    ep: Path,
    source: bytes,
    extra_env: dict[str, str] | None,
    resume_from: dict[str, Any] | None,
) -> None:
    """Write entrypoint.py, kernel-metadata.json, and run.json into a new run directory."""
    source_sha = sha(source)
    core_bundle_sha, core_bootstrap = (None, "") if stage == "infra-smoke" else build_core_bootstrap(root)
    wrapper = build_wrapper_source(
        run_id, stage, device, source_sha, build_env_lines(extra_env), core_bootstrap, source
    )
    (run / "entrypoint.py").write_text(wrapper, encoding="utf-8")
    meta = load(template)
    meta.update(
        id=f"{owner}/vms-{stage}-{run_id}",
        title=f"VMS {stage.upper()} {run_id}",
        enable_gpu=device == "t4",
        enable_internet=bool(internet),
        dataset_sources=[ref_slug(x) for x in dataset_sources],
        kernel_sources=[ref_slug(x) for x in kernel_sources],
    )
    dump(run / "kernel-metadata.json", meta)
    write_run_json(
        run, root, run_id, stage, meta["id"], device, ep, extra_env, (source_sha, core_bundle_sha), resume_from
    )


def resolve_resume_entrypoint(root: Path, entrypoint: Path | None, mapped_ep: str | None, raw_ep: Any) -> Path | None:
    """Resolve inherited entrypoint path for a resumed Kaggle run."""
    if entrypoint is not None or not mapped_ep:
        return entrypoint
    cand = Path(mapped_ep) if Path(mapped_ep).is_absolute() else root / mapped_ep
    if not cand.is_file():
        raise FileNotFoundError(f"Inherited entrypoint not found: {cand} (from {raw_ep!r})")
    return cand


def build_resume_context(
    prev_spec: dict[str, Any],
    prev_owner: str,
    prev_slug: str,
    ckpt: str,
    mode: str | None,
    max_samples: int | None,
    extra_env: dict[str, str] | None,
    target_stage: str,
    mapped_ep: str | None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Build inherited environment variables and resume lineage metadata."""
    env_map = {**dict(prev_spec.get("extra_env") or {}), **(extra_env or {})}
    env_map["VMS_TRAIN_MODE"] = "exact_resume"
    env_map["VMS_RESUME_CKPT"] = f"/kaggle/input/notebooks/{prev_owner}/{prev_slug}/vms-output/{ckpt}"
    if mode is not None:
        env_map["VMS_QLORA_MODE"] = mode
    if max_samples is not None:
        env_map["VMS_MAX_TRAIN_SAMPLES"] = str(max_samples)
    resume_meta = {
        "resumed_from_run_id": prev_spec["run_id"],
        "resumed_from_kernel": prev_spec["kernel"],
        "resumed_checkpoint": ckpt,
    }
    if target_stage != prev_spec["stage"]:
        resume_meta["resumed_from_legacy_stage"] = prev_spec["stage"]
    prev_ep = prev_spec.get("entrypoint_path")
    if prev_ep and mapped_ep and mapped_ep != prev_ep.replace("\\", "/"):
        resume_meta["resumed_from_legacy_entrypoint"] = prev_ep
    return env_map, resume_meta
