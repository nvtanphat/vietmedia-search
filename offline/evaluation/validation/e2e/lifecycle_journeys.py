"""Lifecycle, delete/purge, and cross-workspace isolation E2E journeys (J7-J9)."""

from __future__ import annotations

from typing import Any

from ..common import gate
from .fixtures import wait_job


def check_cross_workspace_isolation(
    api: Any, hdr_b: dict[str, str], ws_a: str, ws_b: str, re_aid: str, ov_q0: str
) -> dict[str, Any]:
    cw_codes = {
        "get_asset": api.get(f"/v1/assets/{re_aid}", params={"workspace_id": ws_a}, headers=hdr_b).status_code,
        "search": api.post("/v1/search", headers=hdr_b, json={"workspace_id": ws_a, "query": ov_q0}).status_code,
        "qa": api.post("/v1/qa", headers=hdr_b, json={"workspace_id": ws_a, "question": "giá bao nhiêu"}).status_code,
        "delete": api.delete(f"/v1/assets/{re_aid}", params={"workspace_id": ws_a}, headers=hdr_b).status_code,
    }
    ws_b_res = api.post("/v1/search", headers=hdr_b, json={"workspace_id": ws_b, "query": ov_q0}).json().get("results")
    cw_checks = {
        **{f"{k}_denied": code in (403, 404) for k, code in cw_codes.items()},
        "ws_b_search_empty": not ws_b_res,
    }
    return gate("j9_cross_workspace_isolation", all(cw_checks.values()), {"codes": cw_codes, **cw_checks}, True)


def check_delete_zero_orphans(
    api: Any, qd: Any, pg_eng: Any, hdr_a: dict[str, str], ws_a: str, active_gen: str, del_aid: str
) -> dict[str, Any]:
    from qdrant_client import models as qm
    from sqlalchemy import text

    del_resp = api.delete(f"/v1/assets/{del_aid}", params={"workspace_id": ws_a}, headers=hdr_a).json()
    del_job = wait_job(api, hdr_a, ws_a, del_resp["id"], timeout_s=120.0)
    coll_name = f"vietmedia_{active_gen.replace('/', '_').replace(':', '_')}"
    orphans = qd.scroll(
        collection_name=coll_name,
        scroll_filter=qm.Filter(must=[qm.FieldCondition(key="asset_id", match=qm.MatchValue(value=del_aid))]),
        limit=10,
    )[0]
    sql = (
        "SELECT COUNT(*) FROM embedding_refs er JOIN segments s ON s.id = er.segment_id "
        "JOIN asset_versions av ON av.id = s.asset_version_id WHERE av.asset_id = :aid"
    )
    with pg_eng.connect() as conn:
        pg_orphans = conn.execute(text(sql), {"aid": del_aid}).fetchone()[0]
    ok = del_job["state"] == "READY" and not orphans and int(pg_orphans) == 0
    return gate(
        "j8_delete_purge_zero_orphans",
        ok,
        {"del_state": del_job["state"], "qdrant_orphans": len(orphans), "pg_orphan_refs": int(pg_orphans)},
        0,
    )


def _simulate_retry_and_restart(
    api: Any, pg_eng: Any, stack: Any, hdr_a: dict[str, str], ws_a: str, job_id: str, ov_q0: str
) -> tuple[Any, str, bool, Any]:
    import httpx
    from sqlalchemy import text

    with pg_eng.begin() as conn:
        sql = "UPDATE jobs SET state='FAILED_RETRYABLE', retryable=true, last_error='simulated_e2e_transient' WHERE id=:jid"
        conn.execute(text(sql), {"jid": job_id})
    r_ret = api.post(f"/v1/jobs/{job_id}/retry", params={"workspace_id": ws_a}, headers=hdr_a)
    ret_job = (
        wait_job(api, hdr_a, ws_a, job_id, timeout_s=180.0)
        if r_ret.status_code == 202
        else {"state": f"HTTP_{r_ret.status_code}"}
    )
    api_restart_ok = stack.restart_api()
    if api_restart_ok:
        api.close()
        api = httpx.Client(base_url="http://127.0.0.1:8000", timeout=90.0)
    r_after = (
        api.post("/v1/search", headers=hdr_a, json={"workspace_id": ws_a, "query": ov_q0, "top_k": 5})
        if api_restart_ok
        else None
    )
    return api, ret_job["state"], api_restart_ok, r_after


def _run_reindex_retry_and_restart(
    api: Any, pg_eng: Any, stack: Any, hdr_a: dict[str, str], ws_a: str, re_aid: str, ov_q0: str
) -> tuple[Any, dict[str, Any]]:
    re_jid = api.post(f"/v1/assets/{re_aid}/reindex", params={"workspace_id": ws_a}, headers=hdr_a).json()["id"]
    re_job = wait_job(api, hdr_a, ws_a, re_jid, timeout_s=180.0)
    api, ret_state, api_restart_ok, r_after = _simulate_retry_and_restart(
        api, pg_eng, stack, hdr_a, ws_a, re_job["id"], ov_q0
    )
    j7_ok = (
        re_job["state"] == "READY"
        and ret_state == "READY"
        and api_restart_ok
        and r_after is not None
        and r_after.status_code == 200
    )
    g = gate(
        "j7_reindex_retry_and_restart",
        j7_ok,
        {"reindex": re_job["state"], "retry": ret_state, "restart_ok": api_restart_ok},
        "READY",
    )
    return api, g


def journey_lifecycle_and_isolation(
    api: Any,
    qd: Any,
    pg_eng: Any,
    stack: Any,
    *,
    hdr_a: dict[str, str],
    ws_a: str,
    hdr_b: dict[str, str],
    ws_b: str,
    active_gen: str,
    uploaded: list[tuple[str, str, str]],
    ov_q0: str,
) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]:
    re_aid, del_aid = uploaded[0][1], uploaded[1][1]
    api, j7_gate = _run_reindex_retry_and_restart(api, pg_eng, stack, hdr_a, ws_a, re_aid, ov_q0)
    j8_gate = check_delete_zero_orphans(api, qd, pg_eng, hdr_a, ws_a, active_gen, del_aid)
    j9_gate = check_cross_workspace_isolation(api, hdr_b, ws_a, ws_b, re_aid, ov_q0)
    return api, [j7_gate, j8_gate], [j9_gate]
