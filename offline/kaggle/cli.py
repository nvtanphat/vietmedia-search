#!/usr/bin/env python3
"""Kaggle CLI controller; no application, model, or benchmark implementation."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "configs/stages.json"
TEMPLATE = ROOT / "offline/kaggle/metadata.json"

# Read-only aliases allowing `resume` on historical pre-migration run directories
# without rewriting historical run.json or breaking checkpoint provenance.
_LEGACY_STAGE_ALIASES: dict[str, str] = {
    "smoke": "infra-smoke",
    "nb00": "data-audit",
    "nb01": "retrieval-smoke",
    "nb01-qa": "qa-smoke",
    "nb02": "image-baseline",
    "nb03": "video-baseline",
    "nb04": "derived-features",
    "nb05": "dev-ablation",
    "nb05-retrieval-ft": "retrieval-ft",
    "nb05-qa": "qa-dev",
    "nb05-qa-qlora": "qa-qlora",
    "nb06": "frozen-retrieval-eval",
    "nb06-qa": "frozen-qa-eval",
}

_LEGACY_ENTRYPOINT_ALIASES: dict[str, str] = {
    "kaggle/kernels/smoke/smoke.py": "offline/kaggle/kernels/smoke/infra.py",
    "kaggle/kernels/smoke_infra/smoke.py": "offline/kaggle/kernels/smoke/infra.py",
    "kaggle/kernels/smoke/infra.py": "offline/kaggle/kernels/smoke/infra.py",
    "kaggle/kernels/smoke/qa.py": "offline/kaggle/kernels/smoke/qa.py",
    "kaggle/kernels/smoke/retrieval.py": "offline/kaggle/kernels/smoke/retrieval.py",
    "kaggle/kernels/smoke/retrieval_ft.py": "offline/kaggle/kernels/smoke/retrieval_ft.py",
    "kaggle/kernels/smoke/retrieval_parity.py": "offline/kaggle/kernels/smoke/retrieval_parity.py",
    "kaggle/kernels/smoke/serving.py": "offline/kaggle/kernels/smoke/serving.py",
    "kaggle/kernels/baselines/image_retrieval.py": "offline/kaggle/kernels/baselines/image_retrieval.py",
    "kaggle/kernels/baselines/video_retrieval.py": "offline/kaggle/kernels/baselines/video_retrieval.py",
    "kaggle/kernels/perception/features.py": "offline/kaggle/kernels/perception/features.py",
    "kaggle/kernels/ablation/qa_dev.py": "offline/kaggle/kernels/ablation/qa_dev.py",
    "kaggle/kernels/ablation/qa_resolution_ocr.py": "offline/kaggle/kernels/ablation/qa_resolution_ocr.py",
    "kaggle/kernels/ablation/retrieval_dev.py": "offline/kaggle/kernels/ablation/retrieval_dev.py",
    "kaggle/kernels/ablation/video_pooling.py": "offline/kaggle/kernels/ablation/video_pooling.py",
    "kaggle/kernels/training/qwen_qlora.py": "offline/kaggle/kernels/training/qwen_qlora.py",
    "kaggle/kernels/training/msvd_siglip2.py": "offline/kaggle/kernels/training/msvd_siglip2.py",
    "kaggle/kernels/evaluation/retrieval.py": "offline/kaggle/kernels/evaluation/retrieval.py",
    "kaggle/kernels/evaluation/qa.py": "offline/kaggle/kernels/evaluation/qa.py",
    "kaggle/kernels/nb01/retrieval_smoke.py": "offline/kaggle/kernels/smoke/retrieval.py",
    "kaggle/kernels/nb01/retrieval_lora_parity_smoke.py": "offline/kaggle/kernels/smoke/retrieval_parity.py",
    "kaggle/kernels/nb01/g5_serving_integration_smoke.py": "offline/kaggle/kernels/smoke/serving.py",
    "kaggle/kernels/nb01_qa/qwen_qa_smoke.py": "offline/kaggle/kernels/smoke/qa.py",
    "kaggle/kernels/nb02/image_retrieval_baseline.py": "offline/kaggle/kernels/baselines/image_retrieval.py",
    "kaggle/kernels/nb03/video_retrieval_baseline.py": "offline/kaggle/kernels/baselines/video_retrieval.py",
    "kaggle/kernels/nb04/derived_features.py": "offline/kaggle/kernels/perception/features.py",
    "kaggle/kernels/nb05/dev_ablation.py": "offline/kaggle/kernels/ablation/retrieval_dev.py",
    "kaggle/kernels/nb05_qa/viinfographic_dev_qa.py": "offline/kaggle/kernels/ablation/qa_dev.py",
    "kaggle/kernels/nb05_qa_diag/diagnostic_2x2_and_ocr.py": "offline/kaggle/kernels/ablation/qa_resolution_ocr.py",
    "kaggle/kernels/nb05_qa_qlora/train_qlora.py": "offline/kaggle/kernels/training/qwen_qlora.py",
    "kaggle/kernels/nb05_qa_qlora/eval_final_qa.py": "offline/kaggle/kernels/evaluation/qa.py",
    "kaggle/kernels/nb05_retrieval_ft/train_siglip2.py": "offline/kaggle/kernels/smoke/retrieval_ft.py",
    "kaggle/kernels/nb05_retrieval_ft/msvd_full_train_hf.py": "offline/kaggle/kernels/training/msvd_siglip2.py",
    "kaggle/kernels/nb05_retrieval_ft/msvd_lora_pilot_hf.py": "offline/kaggle/kernels/training/msvd_siglip2.py",
    "kaggle/kernels/nb05_retrieval_ft/eval_openviic_transfer.py": "offline/kaggle/kernels/evaluation/retrieval.py",
    "kaggle/kernels/nb05_retrieval_ft/video_ablation_hf.py": "offline/kaggle/kernels/ablation/video_pooling.py",
    "kaggle/kernels/nb06/frozen_retrieval_eval.py": "offline/kaggle/kernels/evaluation/retrieval.py",
    "kaggle/kernels/nb06_qa/frozen_qa_eval.py": "offline/kaggle/kernels/evaluation/qa.py",
    "kaggle/kernels/training_qa/train_qlora.py": "offline/kaggle/kernels/training/qwen_qlora.py",
    "kaggle/kernels/training_qa/eval_final_qa.py": "offline/kaggle/kernels/evaluation/qa.py",
    "kaggle/kernels/training_retrieval/train_siglip2.py": "offline/kaggle/kernels/smoke/retrieval_ft.py",
    "kaggle/kernels/training_retrieval/msvd_full_train_hf.py": "offline/kaggle/kernels/training/msvd_siglip2.py",
    "kaggle/kernels/training_retrieval/msvd_lora_pilot_hf.py": "offline/kaggle/kernels/training/msvd_siglip2.py",
    "kaggle/kernels/training_retrieval/eval_openviic_transfer.py": "offline/kaggle/kernels/evaluation/retrieval.py",
    "kaggle/kernels/training_retrieval/video_ablation_hf.py": "offline/kaggle/kernels/ablation/video_pooling.py",
    "kaggle/kernels/training/siglip2.py": "offline/kaggle/kernels/smoke/retrieval_ft.py",
    "kaggle/kernels/training/msvd_full_train.py": "offline/kaggle/kernels/training/msvd_siglip2.py",
    "kaggle/kernels/training/msvd_lora_pilot.py": "offline/kaggle/kernels/training/msvd_siglip2.py",
    "kaggle/kernels/training/openviic_transfer.py": "offline/kaggle/kernels/evaluation/retrieval.py",
    "kaggle/kernels/training/qwen_eval.py": "offline/kaggle/kernels/evaluation/qa.py",
    "kaggle/kernels/training/video_pooling.py": "offline/kaggle/kernels/ablation/video_pooling.py",
    "kaggle/kernels/evaluation/frozen_retrieval_eval.py": "offline/kaggle/kernels/evaluation/retrieval.py",
    "kaggle/kernels/evaluation/retrieval_frozen.py": "offline/kaggle/kernels/evaluation/retrieval.py",
    "kaggle/kernels/evaluation/openviic_transfer.py": "offline/kaggle/kernels/evaluation/retrieval.py",
    "kaggle/kernels/evaluation/frozen_qa_eval.py": "offline/kaggle/kernels/evaluation/qa.py",
    "kaggle/kernels/evaluation/qa_frozen.py": "offline/kaggle/kernels/evaluation/qa.py",
    "kaggle/kernels/evaluation/qwen_eval.py": "offline/kaggle/kernels/evaluation/qa.py",
}


def resolve_stage_and_entrypoint(raw_stage: str, raw_entrypoint: str | None) -> tuple[str, str | None]:
    """Resolve legacy pre-migration stage keys and entrypoint paths strictly against stages.json."""
    stages = load(CATALOG)["stages"]
    stage = _LEGACY_STAGE_ALIASES.get(raw_stage, raw_stage)
    if stage not in stages:
        raise ValueError(f"Unknown stage {raw_stage!r} (resolved={stage!r}); not in {CATALOG.name}")
    if raw_entrypoint is None:
        return stage, None
    norm = raw_entrypoint.replace("\\", "/")
    mapped = _LEGACY_ENTRYPOINT_ALIASES.get(norm, norm)
    return stage, mapped


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path: Path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def valid_owner(owner):
    if not owner or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,49}", owner):
        raise ValueError("Pass your lowercase Kaggle username with --owner or KAGGLE_USERNAME")
    return owner


def ref_slug(value):
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*", value):
        raise ValueError(f"Invalid source reference: {value!r}")
    if any(x in {".", ".."} for x in value.split("/")):
        raise ValueError("Invalid source path")
    return value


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
    core_bundle_sha = None
    core_bootstrap = ""
    if stage != "infra-smoke":
        # Embed the deterministic src/vietmedia bundle so Kaggle executes the exact local AI core.
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from offline.kaggle.package_core import build_core_bundle

        with tempfile.TemporaryDirectory() as td:
            bundle_dir = Path(td)
            b_manifest = build_core_bundle(bundle_dir)
            bundle_bytes = (bundle_dir / b_manifest["bundle_file"]).read_bytes()
            core_bundle_sha = b_manifest["bundle_sha256"]
            core_bootstrap = (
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
    env_lines = ""
    if extra_env:
        for k, v in sorted(extra_env.items()):
            if not re.fullmatch(r"VMS_[A-Z0-9_]+", k):
                raise ValueError(f"Only VMS_* runtime variables may be propagated, got {k!r}")
            env_lines += f"os.environ[{k!r}] = {str(v)!r}\n"
    # No hidden multi-file upload assumptions: only one code_file is sent to Kaggle.
    wrapper = (
        "# Generated by local controller. Do not edit after prepare.\n"
        "import base64, os, hashlib\n"
        f"os.environ['VMS_RUN_ID'] = {run_id!r}\n"
        f"os.environ['VMS_STAGE'] = {stage!r}\n"
        f"os.environ['VMS_DEVICE'] = {device!r}\n"
        f"os.environ['VMS_SOURCE_SHA256'] = {source_sha!r}\n"
        "os.environ['VMS_OUTPUT_DIR'] = '/kaggle/working/vms-output'\n"
        f"{env_lines}"
        f"{core_bootstrap}"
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
    target_owner = owner or prev_owner
    kernel_sources = list(dict.fromkeys([*prev_meta.get("kernel_sources", []), prev_spec["kernel"]]))
    dataset_sources = list(prev_meta.get("dataset_sources", []))

    prev_stage_raw = prev_spec["stage"]
    prev_ep_raw = prev_spec.get("entrypoint_path")
    target_stage, mapped_ep = resolve_stage_and_entrypoint(prev_stage_raw, prev_ep_raw)

    resolved_entrypoint = entrypoint
    if resolved_entrypoint is None and mapped_ep:
        cand = Path(mapped_ep)
        if not cand.is_absolute():
            cand = ROOT / cand
        if not cand.is_file():
            raise FileNotFoundError(f"Inherited entrypoint not found: {cand} (from {prev_ep_raw!r})")
        resolved_entrypoint = cand

    # Exact resume must always force VMS_TRAIN_MODE=exact_resume (never accidentally inherit warm_start).
    env_map = dict(prev_spec.get("extra_env") or {})
    env_map.update(extra_env or {})
    env_map["VMS_TRAIN_MODE"] = "exact_resume"
    env_map["VMS_RESUME_CKPT"] = f"/kaggle/input/notebooks/{prev_owner}/{prev_slug}/vms-output/{ckpt}"
    if mode is not None:
        env_map["VMS_QLORA_MODE"] = mode
    if max_samples is not None:
        env_map["VMS_MAX_TRAIN_SAMPLES"] = str(max_samples)
    out_workdir = workdir or prev_run.parent
    resume_meta = {
        "resumed_from_run_id": prev_spec["run_id"],
        "resumed_from_kernel": prev_spec["kernel"],
        "resumed_checkpoint": ckpt,
    }
    if target_stage != prev_stage_raw:
        resume_meta["resumed_from_legacy_stage"] = prev_stage_raw
    if prev_ep_raw and mapped_ep and mapped_ep != prev_ep_raw.replace("\\", "/"):
        resume_meta["resumed_from_legacy_entrypoint"] = prev_ep_raw
    return prepare(
        stage=target_stage,
        owner=target_owner,
        device=prev_spec["device"],
        workdir=out_workdir,
        entrypoint=resolved_entrypoint,
        internet=True,
        dataset_sources=dataset_sources,
        kernel_sources=kernel_sources,
        extra_env=env_map,
        resume_from=resume_meta,
    )


def validate_run(run):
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


def command(args, dry=False):
    exe = shutil.which("kaggle")
    if dry:
        print(json.dumps(["kaggle", *args], ensure_ascii=False))
        return
    if not exe:
        raise RuntimeError("Kaggle CLI not installed. Install requirements-kaggle-cli.txt")
    # Never dump credentials, environment or auth token to log.
    subprocess.run([exe, *args], check=True)


def submit(run, timeout, dry=False):
    run, spec = validate_run(run)
    marker = run / "submission.json"
    argv = ["kernels", "push", "-p", str(run), "--timeout", str(timeout)]
    if spec["device"] == "t4":
        argv += ["--accelerator", "NvidiaTeslaT4"]
    if dry:
        return command(argv, dry=True)
    # Unique slug per run, never repush automatically; ambiguous errors require reconciliation.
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


def ref(run, version):
    _, spec = validate_run(run)
    if version is not None and version < 1:
        raise ValueError("Version must be positive")
    return spec["kernel"] + (f"/{version}" if version is not None else "")


def validate_output(folder, spec):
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


def collect(run, version, dest, dry=False):
    run, spec = validate_run(run)
    dest = Path(dest or run / "output").resolve()
    if dest.exists():
        raise ValueError("Destination must be new; no overwrite")
    if dry:
        return command(["kernels", "output", ref(run, version), "-p", str(dest)], True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".download-", dir=dest.parent))
    try:
        command(["kernels", "output", ref(run, version), "-p", str(temp)])
        validate_output(temp, spec)
        temp.rename(dest)
        print(f"Verified artifact round-trip: {dest} (NOT AI quality gate)")
    except BaseException:
        print(f"Unverified partial output retained: {temp}", file=sys.stderr)
        raise


def main(argv=None):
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
    q.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="VMS_KEY=VALUE",
        help="Explicit VMS_* runtime config propagated into Kaggle entrypoint",
    )
    q.add_argument("--entrypoint", type=Path)
    q.add_argument("--workdir", type=Path, default=ROOT / "runs")
    r = ss.add_parser("resume", help="Prepare (and optionally push) a new run resuming from a previous checkpoint")
    r.add_argument("run", type=Path, help="Previous run directory under runs/")
    r.add_argument(
        "--checkpoint", required=True, help="Checkpoint dir name inside previous vms-output/ (e.g. checkpoint_step_400)"
    )
    r.add_argument("--owner", default=None)
    r.add_argument("--mode", choices=["smoke", "pilot", "extended"], default=None)
    r.add_argument("--max-samples", type=int, default=None)
    r.add_argument("--env", action="append", default=[], metavar="VMS_KEY=VALUE")
    r.add_argument("--entrypoint", type=Path)
    r.add_argument("--workdir", type=Path)
    r.add_argument("--push", action="store_true", help="Immediately submit the resumed run")
    r.add_argument("--timeout", type=int, default=21600)
    r.add_argument("--dry-run", action="store_true")
    for name in ("push", "status", "logs", "collect", "verify"):
        a = ss.add_parser(name)
        a.add_argument("run", type=Path)
        if name != "verify":
            a.add_argument("--dry-run", action="store_true")
        if name in ("status", "logs", "collect"):
            a.add_argument("--version", type=int, required=True, help="Version confirmed by Kaggle push/website")
        if name == "push":
            a.add_argument(
                "--timeout",
                type=int,
                default=600,
                help="Remote kernel execution limit in seconds; increase for future stages",
            )
        if name == "collect":
            a.add_argument("--dest", type=Path)
        if name == "verify":
            a.add_argument("--output", required=True, type=Path)
    a = p.parse_args(argv)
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
            extra_env = {}
            for pair in a.env:
                if "=" not in pair:
                    raise ValueError(f"Expected KEY=VALUE for --env, got {pair!r}")
                k, v = pair.split("=", 1)
                extra_env[k.strip()] = v.strip()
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
                    extra_env=extra_env,
                )
            )
        elif a.cmd == "resume":
            extra_env = {}
            for pair in a.env:
                if "=" not in pair:
                    raise ValueError(f"Expected KEY=VALUE for --env, got {pair!r}")
                k, v = pair.split("=", 1)
                extra_env[k.strip()] = v.strip()
            new_run = resume(
                a.run, a.checkpoint, a.owner, a.mode, a.max_samples, a.entrypoint, a.workdir, extra_env=extra_env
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
