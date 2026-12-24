#!/usr/bin/env python3
"""Kaggle CLI controller; no application, model, or benchmark implementation."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from .aliases import LEGACY_ENTRYPOINT_ALIASES as _LEGACY_ENTRYPOINT_ALIASES
from .aliases import LEGACY_STAGE_ALIASES as _LEGACY_STAGE_ALIASES
from .cli_ops import (
    build_cli_parser,
    collect,
    command,
    dump,
    load,
    ref,
    run_doctor_checks,
    sha,
    submit,
    valid_owner,
    validate_output,
    validate_run,
)
from .cli_prepare import (
    build_resume_context,
    resolve_prepare_entrypoint,
    resolve_resume_entrypoint,
    write_prepare_artifacts,
)

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "configs/stages.json"
TEMPLATE = ROOT / "offline/kaggle/metadata.json"

__all__ = [
    "_LEGACY_ENTRYPOINT_ALIASES",
    "_LEGACY_STAGE_ALIASES",
    "collect",
    "dump",
    "load",
    "main",
    "prepare",
    "resolve_stage_and_entrypoint",
    "resume",
    "sha",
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


def _load_validated_stage_source(
    stage: str, entrypoint: Path | None, internet: bool, dataset_sources: Any
) -> tuple[Path, bytes]:
    ep = resolve_prepare_entrypoint(CATALOG, ROOT, stage, entrypoint, load_fn=load)
    source = ep.read_bytes()
    compile(source, str(ep), "exec")
    if len(source) > 512 * 1024:
        raise ValueError("Use a permissioned private code dataset for larger/multi-file projects")
    if stage == "infra-smoke" and (internet or dataset_sources):
        raise ValueError("Infrastructure smoke must not access network or data")
    return ep, source


def prepare(
    stage: str,
    owner: str | None,
    device: str,
    workdir: Path,
    entrypoint: Path | None = None,
    internet: bool = False,
    dataset_sources: Any = (),
    kernel_sources: Any = (),
    extra_env: dict[str, str] | None = None,
    resume_from: dict[str, Any] | None = None,
) -> Path:
    """Prepare a deterministic, SHA-256-locked Kaggle kernel run directory."""
    owner = valid_owner(owner)
    ep, source = _load_validated_stage_source(stage, entrypoint, internet, dataset_sources)
    run_id = uuid.uuid4().hex[:16]
    run = Path(workdir).resolve() / run_id
    run.mkdir(parents=True, exist_ok=False)
    write_prepare_artifacts(
        run,
        ROOT,
        TEMPLATE,
        run_id,
        stage,
        owner,
        device,
        internet,
        dataset_sources,
        kernel_sources,
        ep,
        source,
        extra_env,
        resume_from,
    )
    return run


def resume(
    prev_run: Path | str,
    checkpoint: str,
    owner: str | None = None,
    mode: str | None = None,
    max_samples: int | None = None,
    entrypoint: Path | None = None,
    workdir: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> Path:
    """Prepare a new resumable Kaggle run inheriting entrypoint, datasets, and effective VMS_* env."""
    prev_run, prev_spec = validate_run(prev_run)
    prev_meta = load(prev_run / "kernel-metadata.json")
    ckpt = checkpoint.strip().strip("/")
    if not ckpt or ".." in ckpt or not re.fullmatch(r"[A-Za-z0-9._-]+", ckpt):
        raise ValueError(f"Invalid checkpoint directory name: {checkpoint!r}")
    prev_owner, prev_slug = prev_spec["kernel"].split("/", 1)
    kernel_sources = list(dict.fromkeys([*prev_meta.get("kernel_sources", []), prev_spec["kernel"]]))
    target_stage, mapped_ep = resolve_stage_and_entrypoint(prev_spec["stage"], prev_spec.get("entrypoint_path"))
    resolved_entrypoint = resolve_resume_entrypoint(ROOT, entrypoint, mapped_ep, prev_spec.get("entrypoint_path"))
    env_map, resume_meta = build_resume_context(
        prev_spec, prev_owner, prev_slug, ckpt, mode, max_samples, extra_env, target_stage, mapped_ep
    )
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


def _dispatch_run_cmd(a: argparse.Namespace) -> None:
    if a.cmd == "push":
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


def _dispatch_cmd(a: argparse.Namespace) -> None:
    if a.cmd == "plan":
        print(json.dumps(load(CATALOG), indent=2))
    elif a.cmd == "doctor":
        run_doctor_checks()
    elif a.cmd == "prepare":
        dev = a.device or load(CATALOG)["stages"][a.stage]["device"]
        p = prepare(
            a.stage,
            a.owner,
            dev,
            a.workdir,
            a.entrypoint,
            a.internet,
            a.dataset_source,
            a.kernel_source,
            extra_env=_parse_env_pairs(a.env),
        )
        print(p)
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
    else:
        _dispatch_run_cmd(a)


def main(argv: list[str] | None = None) -> int:
    a = build_cli_parser(CATALOG, ROOT, __doc__).parse_args(argv)
    try:
        _dispatch_cmd(a)
    except (ValueError, OSError, RuntimeError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
