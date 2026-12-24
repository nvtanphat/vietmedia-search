"""Build and verify a portable local release bundle from configs/releases/release_lock.json.

Copies pinned configs, canonical release_lock.json (with portable relative adapter paths),
checksum-verified retrieval and QA LoRA adapters (+ adapter_config.json), and writes
bundle_manifest.json containing SHA-256 checksums for every packaged artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.vietmedia.config import ReleaseLock


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _copy_adapter(src_safetensors: Path, dst_dir: Path) -> dict[str, str]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    for fname in ("adapter_model.safetensors", "adapter_config.json"):
        src = src_safetensors.parent / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing required adapter file: {src}")
        dst = dst_dir / fname
        shutil.copy2(src, dst)
        copied[fname] = _sha256(dst)
    return copied


def _write_portable_lock(lock_path: Path, out_dir: Path) -> ReleaseLock:
    portable_raw = json.loads(lock_path.read_text(encoding="utf-8"))
    portable_raw["retrieval"]["adapter"]["path"] = "adapters/retrieval/adapter_model.safetensors"
    portable_raw["qa"]["adapter"]["path"] = "adapters/qa/adapter_model.safetensors"
    portable_lock_path = out_dir / "release_lock.json"
    portable_lock_path.write_text(json.dumps(portable_raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    portable_lock = ReleaseLock.from_file(portable_lock_path)
    portable_lock.validate(require_locked=True, verify_adapter_files=True, base_dir=out_dir)
    return portable_lock


def _copy_bundle_configs(repo_root: Path, out_dir: Path) -> None:
    cfg_dir = out_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for rel in ("configs/models.json", "configs/stages.json"):
        src = repo_root / rel
        if src.is_file():
            shutil.copy2(src, cfg_dir / src.name)


def build_bundle(
    lock_path: Path,
    repo_root: Path,
    out_dir: Path,
    *,
    include_rollback: bool = True,
) -> Path:
    lock = ReleaseLock.from_file(lock_path)
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=repo_root)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing release bundle dir: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ret_src = (repo_root / lock.retrieval.adapter.path) if lock.retrieval.adapter else None
    qa_src = (repo_root / lock.qa.adapter.path) if lock.qa.adapter else None
    if ret_src is None or qa_src is None:
        raise ValueError("Portable G4 release bundle requires both retrieval and QA LoRA adapters")
    _copy_adapter(ret_src, out_dir / "adapters" / "retrieval")
    _copy_adapter(qa_src, out_dir / "adapters" / "qa")
    if include_rollback:
        rb_qa = repo_root / "runs/48460896e55541ae/output/vms-output/lora_adapter/adapter_model.safetensors"
        if rb_qa.is_file():
            _copy_adapter(rb_qa, out_dir / "rollback" / "qa_exp_a_final")
    portable_lock = _write_portable_lock(lock_path, out_dir)
    _copy_bundle_configs(repo_root, out_dir)
    files = {fp.relative_to(out_dir).as_posix(): _sha256(fp) for fp in sorted(out_dir.rglob("*")) if fp.is_file()}
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "kind": "portable_release_bundle",
        "release_id": lock.release_id,
        "source_config_hash": lock.config_hash(),
        "portable_config_hash": portable_lock.config_hash(),
        "file_count": len(files),
        "files": files,
    }
    manifest_path = out_dir / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path


def verify_bundle(bundle_dir: Path) -> None:
    manifest_path = bundle_dir / "bundle_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing bundle_manifest.json in {bundle_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files") or {}
    if not files:
        raise ValueError("bundle_manifest.json contains no files")
    for rel, expected in files.items():
        fp = bundle_dir / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing file in release bundle: {rel}")
        actual = _sha256(fp)
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {rel}: expected {expected}, got {actual}")
    lock = ReleaseLock.from_file(bundle_dir / "release_lock.json")
    lock.validate(require_locked=True, verify_adapter_files=True, base_dir=bundle_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build or verify a portable VietMedia Search release bundle.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--lock", type=Path, default=Path("configs/releases/release_lock.json"))
    b.add_argument("--repo-root", type=Path, default=Path("."))
    b.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("bundle", type=Path)
    args = ap.parse_args()
    if args.cmd == "build":
        mp = build_bundle(args.lock, args.repo_root, args.out)
        print(f"BUILT_BUNDLE_MANIFEST={mp}")
    else:
        verify_bundle(args.bundle)
        print(f"VERIFIED_BUNDLE_OK={args.bundle}")


if __name__ == "__main__":
    main()
