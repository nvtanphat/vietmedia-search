"""Text normalization, media probing, safe downloading, and audit report writers."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_HTML_PREFIX_RE = re.compile(rb"^\s*(?:<!doctype\s+html|<html\b|<head\b)", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def normalize_vi_text(text: str) -> str:
    """Normalize Vietnamese text with Unicode NFC while preserving accents."""
    nfc = unicodedata.normalize("NFC", text)
    return _WS_RE.sub(" ", nfc).strip()


def split_and_dedup_captions(item_id: str, raw_captions: list[str]) -> list[dict[str, str]]:
    """Split multiline captions, normalize NFC, and dedup by (item_id, normalized)."""
    seen: set[tuple[str, str]] = set()
    records: list[dict[str, str]] = []
    for raw in raw_captions:
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            norm = normalize_vi_text(stripped)
            key = (item_id, norm.lower())
            if key in seen:
                continue
            seen.add(key)
            records.append({"raw": stripped, "normalized": norm})
    return records


def is_probably_html(data: bytes) -> bool:
    """Detect login or virus-scan HTML responses masquerading as binary downloads."""
    return bool(_HTML_PREFIX_RE.match(data[:256]))


def sha256_file(path: Path) -> str:
    """Return SHA-256 hex digest for a file."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download_file(
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    retries: int = 3,
    timeout: int = 60,
) -> Path:
    """Download a file with retry, HTTP Range resume, HTML rejection, and optional SHA-256 check."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            existing = part.stat().st_size if part.is_file() else 0
            headers = {"User-Agent": "vietmedia-search-g0/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                if mode == "wb":
                    existing = 0
                first_chunk = resp.read(65536)
                if mode == "wb" and is_probably_html(first_chunk):
                    raise ValueError(f"HTML response received instead of binary file from {url}")
                with part.open(mode) as f:
                    if first_chunk:
                        f.write(first_chunk)
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        f.write(chunk)
            if expected_sha256 and sha256_file(part) != expected_sha256:
                part.unlink(missing_ok=True)
                raise ValueError(f"SHA-256 mismatch for downloaded file {dest.name}")
            part.replace(dest)
            return dest
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_exc = exc
            if isinstance(exc, ValueError):
                raise
            if attempt < retries:
                time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_exc}")


def probe_media_ffprobe(path: Path) -> dict[str, Any]:
    """Probe duration and video/audio streams using ffprobe when available."""
    if not shutil.which("ffprobe"):
        return {"decode_status": "ffprobe_unavailable", "duration_ms": None, "has_video": None, "has_audio": None}
    cmd = ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "decode_status": f"probe_error:{type(exc).__name__}",
            "duration_ms": None,
            "has_video": None,
            "has_audio": None,
        }
    if proc.returncode != 0:
        return {"decode_status": "decode_failed", "duration_ms": None, "has_video": None, "has_audio": None}
    try:
        info = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"decode_status": "decode_failed", "duration_ms": None, "has_video": None, "has_audio": None}
    streams = info.get("streams", [])
    has_video = any(s.get("codec_type") == "video" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    raw_duration = info.get("format", {}).get("duration")
    duration_ms = int(round(float(raw_duration) * 1000)) if raw_duration is not None else None
    return {
        "decode_status": "ok" if (has_video or has_audio) else "no_streams",
        "duration_ms": duration_ms,
        "has_video": has_video,
        "has_audio": has_audio,
    }


def inspect_image_header(path: Path) -> str:
    """Validate basic image file magic bytes and reject HTML error pages."""
    try:
        head = path.read_bytes()[:32]
    except OSError:
        return "read_error"
    if not head:
        return "empty_file"
    if is_probably_html(head):
        return "html_not_media"
    if head.startswith(b"\xff\xd8\xff") or head.startswith(b"\x89PNG\r\n\x1a\n") or head.startswith(b"RIFF"):
        return "ok"
    return "unknown_magic"


def load_json(path: Path) -> Any:
    """Load UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    """Write formatted UTF-8 JSON file, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_manifest_table(out_dir: Path, rows: list[dict[str, Any]]) -> str:
    """Write manifest.parquet if pyarrow is installed, otherwise manifest.jsonl."""
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        out_path = out_dir / "manifest.parquet"
        table = pa.Table.from_pylist(rows) if rows else pa.table({})
        pq.write_table(table, out_path)
        return "manifest.parquet"
    except ImportError:
        out_path = out_dir / "manifest.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return "manifest.jsonl"


def write_qrels(path: Path, qrels: list[dict[str, str]]) -> None:
    """Write TSV qrels file."""
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["query_id", "doc_id", "relevance", "dataset", "split"], delimiter="\t")
        writer.writeheader()
        writer.writerows(qrels)


def write_license_register(path: Path, dataset_plan: dict[str, dict[str, Any]]) -> None:
    """Write CSV dataset license and rights register."""
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["dataset", "source", "revision", "task", "rights_status", "external_api_rights"]
        )
        writer.writeheader()
        for ds_id, meta in sorted(dataset_plan.items()):
            writer.writerow(
                {
                    "dataset": ds_id,
                    "source": meta.get("source", ""),
                    "revision": meta.get("revision", ""),
                    "task": meta.get("task", ""),
                    "rights_status": meta.get("rights_status", "unreviewed"),
                    "external_api_rights": meta.get("external_api_rights", "unreviewed"),
                }
            )


def write_dataset_card(path: Path, report: dict[str, Any], seed: int) -> None:
    """Write Markdown summary card for audited datasets."""
    lines = [
        "# VietMedia Search — Dataset Audit Card",
        "",
        f"- Gate status: **{report['gate_status']}**",
        f"- Seed: `{seed}`",
        "",
        "| Dataset | Present | Items | Missing | Decode Failed | Rights | External API |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for ds_id, info in sorted(report["datasets"].items()):
        lines.append(
            f"| {ds_id} | {info['present']} | {info['item_count']} | {info['missing_count']} "
            f"| {info['decode_failed_count']} | {info['rights_status']} | {info['external_api_rights']} |"
        )
    if report["blockers"]:
        lines.extend(["", "## Blockers", ""])
        for b in report["blockers"]:
            lines.append(f"- {b}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
