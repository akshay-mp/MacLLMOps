import json
import os
from pathlib import Path
import tempfile
import unittest

from harness.security import (
    AuditLogger,
    generate_token,
    is_loopback_host,
    redact_secrets,
    redact_structure,
    validate_host_header,
    validate_loopback_url,
    validate_origin_header,
    validate_workspace_path,
    verify_bearer,
    write_private_json,
)


class SecurityTests(unittest.TestCase):
    def test_bearer_verification_constant_time(self):
        token = generate_token(32)
        self.assertTrue(verify_bearer(f"Bearer {token}", token))
        self.assertTrue(verify_bearer(f"bearer   {token}", token))
        self.assertFalse(verify_bearer(f"Bearer {token}x", token))
        self.assertFalse(verify_bearer(f"Basic {token}", token))
        self.assertFalse(verify_bearer(None, token))
        self.assertFalse(verify_bearer(f"Bearer {token}", ""))

    def test_secret_redaction_and_structure(self):
        raw = "Authorization: Bearer super_secret_token_12345 sk-proj-abcdefghijklmno12345"
        cleaned = redact_secrets(raw, ("custom_secret_xyz",))
        self.assertNotIn("super_secret_token_12345", cleaned)
        self.assertNotIn("sk-proj-abcdefghijklmno12345", cleaned)
        self.assertIn("[REDACTED]", cleaned)

        nested = redact_structure({
            "api_key": "abc12345",
            "token_budget": 8192,
            "prompt_tokens": 1200,
            "nested": {"token": "tok99999", "ok": True},
        })
        self.assertEqual(nested["api_key"], "[REDACTED]")
        self.assertEqual(nested["token_budget"], 8192)
        self.assertEqual(nested["prompt_tokens"], 1200)
        self.assertEqual(nested["nested"]["token"], "[REDACTED]")
        self.assertTrue(nested["nested"]["ok"])

    def test_loopback_url_and_headers(self):
        self.assertTrue(is_loopback_host("127.0.0.1"))
        self.assertTrue(is_loopback_host("localhost"))
        self.assertTrue(is_loopback_host("::1"))
        self.assertFalse(is_loopback_host("example.com"))
        self.assertFalse(is_loopback_host("192.168.1.10"))

        self.assertEqual(validate_loopback_url("http://127.0.0.1:8080/"), "http://127.0.0.1:8080")
        self.assertEqual(validate_loopback_url("http://localhost:11434/v1"), "http://localhost:11434/v1")
        for bad in (
            "https://example.com/v1",
            "ftp://127.0.0.1:8080/v1",
            "http://user:pass@127.0.0.1:8080/v1",
            "http://127.0.0.1:8080/v1#frag",
        ):
            with self.assertRaises(ValueError):
                validate_loopback_url(bad)

        self.assertTrue(validate_host_header("127.0.0.1:54321", 54321))
        self.assertTrue(validate_host_header("localhost:54321", 54321))
        self.assertFalse(validate_host_header("evil.com:54321", 54321))
        self.assertFalse(validate_host_header("127.0.0.1:99999", 54321))

        self.assertTrue(validate_origin_header(None))
        self.assertTrue(validate_origin_header("http://127.0.0.1:3000"))
        self.assertFalse(validate_origin_header("https://evil.example.com"))

    def test_workspace_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "my-project"
            state = root / "harness-state"
            proj.mkdir()
            state.mkdir()
            link = root / "link-proj"
            link.symlink_to(proj)

            self.assertEqual(validate_workspace_path(proj, state_dir=state), proj.resolve())
            with self.assertRaises(ValueError):
                validate_workspace_path(link, state_dir=state)
            with self.assertRaises(ValueError):
                validate_workspace_path(state / "sub", state_dir=state)
            with self.assertRaises(ValueError):
                validate_workspace_path(Path("/"), state_dir=state)
            with self.assertRaises(ValueError):
                validate_workspace_path(Path.home(), state_dir=state)

    def test_private_json_and_audit_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "secret-dir" / "state.json"
            write_private_json(cfg, {"ok": True})
            self.assertEqual(cfg.stat().st_mode & 0o777, 0o600)
            self.assertEqual(json.loads(cfg.read_text())["ok"], True)

            audit = AuditLogger(root)
            audit.log("test.event", target="openbot", details={"token": "very_secret_abc"})
            self.assertEqual(audit.path.stat().st_mode & 0o777, 0o600)
            recent = audit.recent(10)
            self.assertEqual(len(recent), 1)
            self.assertEqual(recent[0]["details"]["token"], "[REDACTED]")
            self.assertNotIn("very_secret_abc", audit.path.read_text())


if __name__ == "__main__":
    unittest.main()
