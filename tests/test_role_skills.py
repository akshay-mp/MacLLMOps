"""Role guidance is pinned once per run and hash-checked on resume."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from harness.records import read_record, write_record
from harness.role_skills import pin_role_skills


class RoleSkillPinTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.temporary.name) / "run"

    def tearDown(self):
        self.temporary.cleanup()

    def test_creates_allowlisted_pinned_text_with_hashes(self):
        texts = pin_role_skills(self.run_dir)
        self.assertEqual(set(texts), {"planner", "task-breaker", "critic", "worker", "repair"})
        value = read_record(self.run_dir / "role-skills.json")
        self.assertEqual(value["version"], 1)
        self.assertEqual(set(value["roles"]), set(texts))
        self.assertTrue(all(len(text.encode("utf-8")) < 4096 for text in texts.values()))

    def test_resume_reuses_exact_text_and_ignores_unlisted_files(self):
        original = pin_role_skills(self.run_dir)
        (self.run_dir / "role-skills-unknown.json").write_text("ignored", encoding="utf-8")
        resumed = pin_role_skills(self.run_dir)
        self.assertEqual(resumed, original)
        self.assertEqual((self.run_dir / "role-skills-unknown.json").read_text(), "ignored")

    def test_resume_rejects_text_hash_mismatch(self):
        pin_role_skills(self.run_dir)
        path = self.run_dir / "role-skills.json"
        value = read_record(path)
        value["roles"]["planner"]["text"] += "tampered"
        write_record(path, value)
        with self.assertRaisesRegex(ValueError, "hash does not match"):
            pin_role_skills(self.run_dir)

