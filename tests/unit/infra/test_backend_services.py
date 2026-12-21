"""Unit tests for G5 backend storage helpers, point IDs, and JWT auth."""
from __future__ import annotations

import base64
import json
import time
import unittest

from fastapi import HTTPException

from backend.services.auth import hash_password, issue_jwt, verify_jwt, verify_password
from backend.storage import build_object_key, deterministic_point_id


class TestBackendServices(unittest.TestCase):
    def test_password_hash_and_verify_scrypt(self) -> None:
        hashed = hash_password("StrongPass!2026")
        self.assertTrue(hashed.startswith("scrypt$"))
        self.assertTrue(verify_password("StrongPass!2026", hashed))
        self.assertFalse(verify_password("WrongPass!2026", hashed))
        self.assertFalse(verify_password("StrongPass!2026", "corrupt"))
    def test_build_object_key_ignores_raw_filename_and_validates_ext(self) -> None:
        key = build_object_key("ws-1", "asset-1", "a" * 64, "raw", "b" * 64, ".PNG")
        self.assertEqual(key, f"workspaces/ws-1/asset-1/{'a' * 16}/raw/{'b' * 24}.png")
        with self.assertRaises(ValueError):
            build_object_key("ws-1", "asset-1", "a" * 64, "raw", "b" * 64, "../exe")

    def test_deterministic_point_id_is_stable_and_scoped(self) -> None:
        p1 = deterministic_point_id("seg-1", "g_1234", "visual_vi")
        p2 = deterministic_point_id("seg-1", "g_1234", "visual_vi")
        p3 = deterministic_point_id("seg-1", "g_9999", "visual_vi")
        pf1 = deterministic_point_id("seg-1", "g_1234", "visual_vi", fence_attempt=1)
        pf2 = deterministic_point_id("seg-1", "g_1234", "visual_vi", fence_attempt=2)
        self.assertEqual(p1, p2)
        self.assertNotEqual(p1, p3)
        self.assertEqual(pf1, deterministic_point_id("seg-1", "g_1234", "visual_vi", fence_attempt=1))
        self.assertNotEqual(pf1, pf2)
        self.assertNotEqual(pf1, p1)

    def test_jwt_issue_and_verify_roundtrip(self) -> None:
        secret = "unit-test-secret-key-0123456789"
        tok = issue_jwt("user-alice", secret, ttl_s=60)
        principal = verify_jwt(tok, secret)
        self.assertEqual(principal.user_id, "user-alice")

    def test_jwt_rejects_expired_tampered_and_wrong_issuer(self) -> None:
        secret = "unit-test-secret-key-0123456789"
        expired = issue_jwt("user-alice", secret, ttl_s=-10)
        with self.assertRaises(HTTPException) as ctx:
            verify_jwt(expired, secret)
        self.assertEqual(ctx.exception.status_code, 401)

        tok = issue_jwt("user-alice", secret, ttl_s=60)
        tampered = tok[:-2] + ("AA" if tok[-2:] != "AA" else "BB")
        with self.assertRaises(HTTPException) as ctx2:
            verify_jwt(tampered, secret)
        self.assertEqual(ctx2.exception.status_code, 401)

        with self.assertRaises(HTTPException) as ctx3:
            verify_jwt(tok, secret, issuer="other-issuer")
        self.assertEqual(ctx3.exception.status_code, 401)

        with self.assertRaises(HTTPException) as ctx4:
            verify_jwt(tok, "")
        self.assertEqual(ctx4.exception.status_code, 503)

    def test_jwt_rejects_non_hs256_alg(self) -> None:
        header = base64.urlsafe_b64encode(json.dumps({"alg": "none", "typ": "JWT"}).encode()).rstrip(b"=").decode()
        payload = base64.urlsafe_b64encode(
            json.dumps({"sub": "x", "iss": "vietmedia-search", "exp": int(time.time()) + 60}).encode()
        ).rstrip(b"=").decode()
        with self.assertRaises(HTTPException) as ctx:
            verify_jwt(f"{header}.{payload}.sig", "secret")
        self.assertEqual(ctx.exception.status_code, 401)


if __name__ == "__main__":
    unittest.main()
