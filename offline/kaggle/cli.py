#!/usr/bin/env python3
"""Kaggle CLI controller; no application, model, or benchmark implementation."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from .aliases import LEGACY_ENTRYPOINT_ALIASES as _LEGACY_ENTRYPOINT_ALIASES
from .aliases import LEGACY_STAGE_ALIASES as _LEGACY_STAGE_ALIASES
from .cli_ops import collect, command, dump, load, ref, sha, submit, validate_output, validate_run

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "configs/stages.json"
TEMPLATE = ROOT / "offline/kaggle/metadata.json"

__all__ = [
    "_LEGACY_ENTRYPOINT_ALIASES",
    "_LEGACY_STAGE_ALIASES",
    "collect",
    "main",
    "prepare",
    "resolve_stage_and_entrypoint",
    "resume",
    "submit",
    "validate_output",
    "validate_run",
]


def resolve_stage_and_entrypoint(raw_stage: str, raw_entrypoint: str | None) -> tuple[str, str | None]:
    """Resolve legacy pre-migration stage keys and entrypoint paths strictly against stages.json."""
    stages = load(CATALOG)["stages"]
    stage = _LEGACY_STAGE_ALIASES.get(raw_stage, raw_stage)
    if stage not in stages:
        raise ValueError(f"Unknown stage {raw_stage!r} (resolved={stage!r}); not in {CATALOG.name}")
    if raw_entrypoint is None:
        return stage, None
    norm = raw_entrypoint.replace("\\", "/")
    return stage, _LEGACY_ENTRYPOINT_ALIASES.get(norm, norm)


def valid_owner(owner: str | None) -> str:
    if not owner or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,49}", owner):
        raise ValueError("Pass your lowercase Kaggle username with --owner or KAGGLE_USERNAME")
    return owner


def ref_slug(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*", value):
        raise ValueError(f"Invalid source reference: {value!r}")
    if any(x in {".", ".."} for x in value.split("/")):
        raise ValueError("Invalid source path")
    return value


def _build_core_bootstrap() -> tuple[str, str]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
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


def prepare(
    stage,
    owner,
    device,
    workdir,
    entrypoint=None,
    internet=False,
    dataset_sources=(),
    kernel_sources=(),
    extra_env=None,
    resume_from=None,
):
    """Prepare a deterministic, SHA-256-locked Kaggle kernel run directory."""
    owner = valid_owner(owner)
    spec = load(CATALOG)["stages"][stage]
    if entrypoint is None:
        if spec["state"] != "implemented":
            raise ValueError(f"{stage} is PLANNED. Implement AI stage first, then pass --entrypoint explicitly.")
        entrypoint = ROOT / spec["entrypoint"]
    else:
        entrypoint = Path(entrypoint)
        if stage == "infra-smoke":
            raise ValueError("infra-smoke must use the built-in infrastructure-only script")
    if entrypoint.suffix != ".py" or not entrypoint.is_file():
        raise ValueError("Explicit entrypoint must be an existing Python script")
    source = entrypoint.read_bytes()
    compile(source, str(entrypoint), "exec")
    if len(source) > 512 * 1024:
        raise ValueError("Use a permissioned private code dataset for larger/multi-file projects")
    if stage == "infra-smoke" and (internet or dataset_sources):
        raise ValueError("Infrastructure smoke must not access network or data")
    run_id = uuid.uuid4().hex[:16]
    slug = f"vms-{stage}-{run_id}"
    run = Path(workdir).resolve() / run_id
    run.mkdir(parents=True, exist_ok=False)
    source_sha = sha(source)
    core_bundle_sha, core_bootstrap = (None, "") if stage == "infra-smoke" else _build_core_bootstrap()
    env_lines = ""
    for k, v in sorted((extra_env or {}).items()):
        if not re.fullmatch(r"VMS_[A-Z0-9_]+", k):
            raise ValueError(f"Only VMS_* runtime variables may be propagated, got {k!r}")
        env_lines += f"os.environ[{k!r}] = {str(v)!r}\n"
    wrapper = (
        "# Generated by local controller. Do not edit after prepare.\n"
        "import base64, os, hashlib\n"
        f"os.environ['VMS_RUN_ID'] = {run_id!r}\n"
        f"os.environ['VMS_STAGE'] = {stage!r}\n"
        f"os.environ['VMS_DEVICE'] = {device!r}\n"
        f"os.environ['VMS_SOURCE_SHA256'] = {source_sha!r}\n"
        "os.environ['VMS_OUTPUT_DIR'] = '/kaggle/working/vms-output'\n"
        f"{env_lines}{core_bootstrap}"
        f"source = base64.b64decode({base64.b64encode(source).decode()!r})\n"
        "assert hashlib.sha256(source).hexdigest() == os.environ['VMS_SOURCE_SHA256']\n"
        "exec(compile(source, 'stage_entry.py', 'exec'), {'__name__': '__main__', '__file__': 'stage_entry.py'})\n"
    )
    (run / "entrypoint.py").write_text(wrapper, encoding="utf-8")
    meta = load(TEMPLATE)
    meta.update(
        id=f"{owner}/{slug}",
        title=f"VMS {stage.upper()} {run_id}",
        enable_gpu=device == "t4",
        enable_internet=bool(internet),
        dataset_sources=[ref_slug(x) for x in dataset_sources],
        kernel_sources=[ref_slug(x) for x in kernel_sources],
    )
    dump(run / "kernel-metadata.json", meta)
    ep_resolved = entrypoint.resolve()
    try:
        ep_record = ep_resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        ep_record = str(ep_resolved)
    run_meta = {
        "schema_version": 1,
        "run_id": run_id,
        "stage": stage,
        "kernel": meta["id"],
        "device": device,
        "entrypoint_path": ep_record,
        "extra_env": dict(sorted((extra_env or {}).items())),
        "source_sha256": source_sha,
        "core_bundle_sha256": core_bundle_sha,
        "entrypoint_sha256": sha((run / "entrypoint.py").read_bytes()),
        "metadata_sha256": sha((run / "kernel-metadata.json").read_bytes()),
    }
    if resume_from is not None:
        run_meta.update(resume_from)
    dump(run / "run.json", run_meta)
    return run


def resume(
    prev_run, checkpoint, owner=None, mode=None, max_samples=None, entrypoint=None, workdir=None, extra_env=None
):
    """Prepare a new resumable Kaggle run inheriting entrypoint, datasets, and effective VMS_* env."""
    prev_run, prev_spec = validate_run(prev_run)
    prev_meta = load(prev_run / "kernel-metadata.json")
    ckpt = checkpoint.strip().strip("/")
    if not ckpt or ".." in ckpt or not re.fullmatch(r"[A-Za-z0-9._-]+", ckpt):
        raise ValueError(f"Invalid checkpoint directory name: {checkpoint!r}")
    prev_owner, prev_slug = prev_spec["kernel"].split("/", 1)
    kernel_sources = list(dict.fromkeys([*prev_meta.get("kernel_sources", []), prev_spec["kernel"]]))
    target_stage, mapped_ep = resolve_stage_and_entrypoint(prev_spec["stage"], prev_spec.get("entrypoint_path"))
    resolved_entrypoint = entrypoint
    if resolved_entrypoint is None and mapped_ep:
        cand = Path(mapped_ep) if Path(mapped_ep).is_absolute() else ROOT / mapped_ep
        if not cand.is_file():
            raise FileNotFoundError(
                f"Inherited entrypoint not found: {cand} (from {prev_spec.get('entrypoint_path')!r})"
            )
        resolved_entrypoint = cand
    env_map = dict(prev_spec.get("extra_env") or {})
    env_map.update(extra_env or {})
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
    return prepare(
        stage=target_stage,
        owner=owner or prev_owner,
        device=prev_spec["device"],
        workdir=workdir or prev_run.parent,
        entrypoint=resolved_entrypoint,
        internet=True,
        dataset_sources=list(prev_meta.get("dataset_sources", [])),
        kernel_sources=kernel_sources,
        extra_env=env_map,
        resume_from=resume_meta,
    )


def _parse_env_pairs(pairs: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Expected KEY=VALUE for --env, got {pair!r}")
        k, v = pair.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    ss = p.add_subparsers(dest="cmd", required=True)
    ss.add_parser("plan", help="List planned/implemented stages")
    ss.add_parser("doctor", help="Check local CLI version and command help; no authentication probe")
    q = ss.add_parser("prepare")
    q.add_argument("--stage", choices=load(CATALOG)["stages"].keys(), default="infra-smoke")
    q.add_argument("--owner", default=os.environ.get("KAGGLE_USERNAME"))
    q.add_argument("--device", choices=["cpu", "t4"])
    q.add_argument("--internet", action="store_true")
    q.add_argument("--dataset-source", action="append", default=[])
    q.add_argument("--kernel-source", action="append", default=[])
    q.add_argument("--env", action="append", default=[], metavar="VMS_KEY=VALUE")
    q.add_argument("--entrypoint", type=Path)
    q.add_argument("--workdir", type=Path, default=ROOT / "runs")
    r = ss.add_parser("resume", help="Prepare (and optionally push) a new run resuming from a previous checkpoint")
    r.add_argument("run", type=Path)
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--owner", default=None)
    r.add_argument("--mode", choices=["smoke", "pilot", "extended"], default=None)
    r.add_argument("--max-samples", type=int, default=None)
    r.add_argument("--env", action="append", default=[], metavar="VMS_KEY=VALUE")
    r.add_argument("--entrypoint", type=Path)
    r.add_argument("--workdir", type=Path)
    r.add_argument("--push", action="store_true")
    r.add_argument("--timeout", type=int, default=21600)
    r.add_argument("--dry-run", action="store_true")
    for name in ("push", "status", "logs", "collect", "verify"):
        a = ss.add_parser(name)
        a.add_argument("run", type=Path)
        if name != "verify":
            a.add_argument("--dry-run", action="store_true")
        if name in ("status", "logs", "collect"):
            a.add_argument("--version", type=int, required=True)
        if name == "push":
            a.add_argument("--timeout", type=int, default=600)
        if name == "collect":
            a.add_argument("--dest", type=Path)
        if name == "verify":
            a.add_argument("--output", required=True, type=Path)
    return p


def main(argv: list[str] | None = None) -> int:
    a = _build_parser().parse_args(argv)
    try:
        if a.cmd == "plan":
            print(json.dumps(load(CATALOG), indent=2))
        elif a.cmd == "doctor":
            for args in (
                ["--version"],
                ["kernels", "push", "--help"],
                ["kernels", "status", "--help"],
                ["kernels", "logs", "--help"],
                ["kernels", "output", "--help"],
                ["auth", "login", "--help"],
            ):
                command(args)
        elif a.cmd == "prepare":
            device = a.device or load(CATALOG)["stages"][a.stage]["device"]
            print(
                prepare(
                    a.stage,
                    a.owner,
                    device,
                    a.workdir,
                    a.entrypoint,
                    a.internet,
                    a.dataset_source,
                    a.kernel_source,
                    extra_env=_parse_env_pairs(a.env),
                )
            )
        elif a.cmd == "resume":
            new_run = resume(
                a.run,
                a.checkpoint,
                a.owner,
                a.mode,
                a.max_samples,
                a.entrypoint,
                a.workdir,
                extra_env=_parse_env_pairs(a.env),
            )
            print(new_run)
            if a.push:
                if a.timeout <= 0:
                    raise ValueError("timeout must be positive")
                submit(new_run, a.timeout, a.dry_run)
        elif a.cmd == "push":
            if a.timeout <= 0:
                raise ValueError("timeout must be positive")
            submit(a.run, a.timeout, a.dry_run)
        elif a.cmd in ("status", "logs"):
            command(["kernels", a.cmd, ref(a.run, a.version)], a.dry_run)
        elif a.cmd == "collect":
            collect(a.run, a.version, a.dest, a.dry_run)
        elif a.cmd == "verify":
            _, spec = validate_run(a.run)
            validate_output(a.output, spec)
            print("Artifact integrity PASS; no AI quality claim")
    except (ValueError, OSError, RuntimeError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
