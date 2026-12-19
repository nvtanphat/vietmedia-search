#!/usr/bin/env python3
"""Package src/vietmedia into a deterministic, SHA-256-verified zip for Kaggle kernels."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_PKG = ROOT / "src" / "vietmedia"


def build_core_bundle(out_dir: Path, src_pkg: Path = SRC_PKG) -> dict:
    """Create a deterministic zip of src/vietmedia with per-file and bundle SHA-256."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "vietmedia_core.zip"
    files = sorted(p for p in src_pkg.rglob("*.py") if "__pycache__" not in p.parts)
    if not files:
        raise ValueError(f"No Python modules found under {src_pkg}")

    file_hashes: dict[str, str] = {}
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in files:
            arcname = str(fp.relative_to(src_pkg.parents[1])).replace("\\", "/")
            data = fp.read_bytes()
            file_hashes[arcname] = hashlib.sha256(data).hexdigest()
            info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data)

    with bundle_path.open("rb") as f:
        bundle_sha = hashlib.file_digest(f, "sha256").hexdigest()

    manifest = {
        "schema_version": 1,
        "bundle_file": bundle_path.name,
        "bundle_sha256": bundle_sha,
        "file_count": len(files),
        "files": file_hashes,
    }
    manifest_path = out_dir / "core_bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "core_bundle")
    args = parser.parse_args()
    manifest = build_core_bundle(args.out_dir)
    print(f"Packaged {manifest['file_count']} files -> {args.out_dir / manifest['bundle_file']} (sha256={manifest['bundle_sha256'][:12]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
