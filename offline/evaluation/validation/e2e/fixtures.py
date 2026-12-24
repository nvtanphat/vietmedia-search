"""Upload helpers, job polling, auth setup, and fixture loaders for native E2E journeys."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from offline.evaluation import load_msvd_queries, load_openviic_split, normalize_qa_items, sha256_file

from ..common import find_input_file, gate


def upload_and_complete(
    api: Any, hdr: dict[str, str], ws_id: str, path: Path, mime: str, idem: str
) -> tuple[str, str, dict[str, Any]]:
    """Create upload intent, PUT media bytes when not replayed, and mark upload complete."""
    import httpx

    raw = path.read_bytes()
    r_int = api.post(
        "/v1/assets/uploads",
        headers=hdr,
        json={
            "workspace_id": ws_id,
            "filename": path.name,
            "mime": mime,
            "size_bytes": len(raw),
            "sha256": sha256_file(path),
            "idempotency_key": idem,
        },
    )
    r_int.raise_for_status()
    intent = r_int.json()
    if not intent["idempotent_replay"]:
        r_put = httpx.put(intent["upload_url"], content=raw, headers={"Content-Type": mime}, timeout=30.0)
        r_put.raise_for_status()
    r_cmp = api.post(f"/v1/assets/{intent['asset_id']}/complete", params={"workspace_id": ws_id}, headers=hdr)
    r_cmp.raise_for_status()
    return intent["asset_id"], r_cmp.json()["id"], intent


def wait_job(api: Any, hdr: dict[str, str], ws_id: str, job_id: str, timeout_s: float = 240.0) -> dict[str, Any]:
    """Poll job endpoint until READY or FAILED_TERMINAL or timeout."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        r = api.get(f"/v1/jobs/{job_id}", params={"workspace_id": ws_id}, headers=hdr)
        r.raise_for_status()
        j = r.json()
        if j["state"] in ("READY", "FAILED_TERMINAL"):
            return j
        time.sleep(1.5)
    raise TimeoutError(f"Job {job_id} did not settle within {timeout_s}s")


def _register_user(api: Any, email: str, password: str, display_name: str, workspace_name: str) -> Any:
    payload = {"email": email, "password": password, "display_name": display_name, "workspace_name": workspace_name}
    return api.post("/v1/auth/register", json=payload)


def journey_auth(
    api: Any,
) -> tuple[dict[str, str], str, dict[str, str], str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Register/login Alice & Bob, verify bad-password rejection, and create second workspace."""
    r_reg_a = _register_user(api, "alice@vms.local", "StrongPassword123!", "Alice", "WS Alpha")
    r_bad_pw = api.post("/v1/auth/login", json={"email": "alice@vms.local", "password": "WrongPassword!"})
    r_login_a = api.post("/v1/auth/login", json={"email": "alice@vms.local", "password": "StrongPassword123!"})
    hdr_a = {"Authorization": f"Bearer {r_login_a.json()['access_token']}"}
    ws_a = r_login_a.json()["workspaces"][0]["id"]
    r_me = api.get("/v1/auth/me", headers=hdr_a)
    r_ws2 = api.post("/v1/workspaces", headers=hdr_a, json={"name": "WS Alpha 2"})
    r_reg_b = _register_user(api, "bob@vms.local", "StrongPassword456!", "Bob", "WS Beta")
    hdr_b = {"Authorization": f"Bearer {r_reg_b.json()['access_token']}"}
    ws_b = r_reg_b.json()["workspaces"][0]["id"]
    auth_ok = (
        r_reg_a.status_code == 201
        and r_login_a.status_code == 200
        and r_me.status_code == 200
        and r_ws2.status_code == 201
    )
    func_gates = [
        gate("j1_auth_and_workspaces", auth_ok, {"reg_a": r_reg_a.status_code, "ws2": r_ws2.status_code}, "201/200")
    ]
    sec_gates = [gate("auth_bad_password_rejected", r_bad_pw.status_code == 401, r_bad_pw.status_code, 401)]
    return hdr_a, ws_a, hdr_b, ws_b, func_gates, sec_gates


def _extract_msvd_files(ms_json: Path) -> tuple[list[Path], list[str]]:
    ms_ids, _, ms_qtexts, _ = load_msvd_queries(
        json.loads(ms_json.read_text(encoding="utf-8")), max_captions_per_clip=5
    )
    ms_files: list[Path] = []
    for cid in ms_ids[:4]:
        direct = ms_json.parent / cid
        ms_files.append(direct if direct.is_file() else ms_json.parent / "videos" / cid)
    return ms_files, ms_qtexts


def load_e2e_fixtures() -> dict[str, Any]:
    """Load real OpenViIC, MSVD-Vi, and ViInfographicVQA fixtures for native E2E journeys."""
    ov_json = find_input_file("test.json", "vms-openviic-test")
    _, all_ov_paths, _, ov_qtexts, _, _ = load_openviic_split(ov_json, ov_json.parent / "images")
    ms_files, ms_qtexts = _extract_msvd_files(find_input_file("test_rows.json", "vms-msvd-vi-test"))
    f50_json = find_input_file("frozen_qa.json", "vms-viinfographic-test")
    f50_items = normalize_qa_items(json.loads(f50_json.read_text(encoding="utf-8")))
    f50_root = f50_json.parent
    sel_qa = [x for x in f50_items if x["kind"] == "single"][:6] + [x for x in f50_items if x["kind"] == "multi"][:4]
    info_rels = sorted({p for it in sel_qa for p in it["image_paths"]})
    extra_imgs = [
        p.relative_to(f50_root).as_posix()
        for p in sorted((f50_root / "images").rglob("*.jpg"))
        if p.relative_to(f50_root).as_posix() not in info_rels
    ][:4]
    return {
        "all_ov_paths": all_ov_paths,
        "ov_qtexts": ov_qtexts,
        "ms_files": ms_files,
        "ms_qtexts": ms_qtexts,
        "f50_root": f50_root,
        "sel_qa": sel_qa,
        "info_rels_all": info_rels + extra_imgs,
    }
