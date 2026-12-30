"""Retry coaching is bounded, read-only, advisory, and fail-open."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from harness.agents import (
    AgentBridge, COACH_MAX_NOTE_CHARS, GUIDANCE_NOTE_MAX_BYTES,
    _normalize_critic_check,
)


class CoachingTests(unittest.TestCase):
    def _diagnostic(self, origin="rejected_candidate"):
        return [{
            "check": {"id": "service-check"},
            "result": {"passed": False, "exit_code": 1,
                       "failure_kind": "jsonl_reply_count_mismatch",
                       "stderr": "Python AssertionError observed; /private/var/folders/private-output omitted"},
            "origin": origin,
            "rejected_attempt": 1,
            "check_scope": "target",
            "rejected_draft_reused": True,
        }]

    def _milestone(self, **extra):
        return {"id": "service", "description": "Implement the public service operation",
                "owns": ["service.py"], "depends_on": [], **extra}

    def test_coach_gets_only_bounded_owned_context_and_worker_records_advisory(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "service.py").write_text(
                "TOKEN=secret=do-not-share\ndef run(request): return {'ok': True}\n"
            )
            calls = []

            def call(role, prompt, capsule, attempt, **kwargs):
                calls.append((role, prompt, Path(capsule), attempt, kwargs))
                if role == "coach":
                    self.assertEqual(attempt, 1)
                    self.assertEqual(list(Path(capsule).iterdir()), [])
                    return {"text": "Check the response count before adding another operation.",
                            "session_id": "coach-session", "model_calls": 1,
                            "event_metrics": {"tool_calls": 0}}
                return {"exit_code": 0, "session_id": "worker-session"}

            bridge = AgentBridge(call, root, config={
                "goal": "Implement a public operation without exposing token=private-value",
                "guidance_note": "Keep the public response stable.",
            })
            milestone = self._milestone(guidance_note="Repair only this retry's output count.")
            bridge.implement(milestone, root, self._diagnostic(), 2)

            self.assertEqual([call[0] for call in calls], ["coach", "worker"])
            coach_prompt = calls[0][1]
            self.assertIn("1–2 short actionable sentences", coach_prompt)
            self.assertIn("about 60 words", coach_prompt)
            self.assertIn(f"at most {COACH_MAX_NOTE_CHARS} characters", coach_prompt)
            self.assertIn("operator correction take priority", coach_prompt)
            self.assertIn("Python AssertionError observed", coach_prompt)
            self.assertIn("jsonl_reply_count_mismatch", coach_prompt)
            self.assertIn('"check_scope":"target"', coach_prompt)
            self.assertIn('"rejected_draft_reused":true', coach_prompt)
            self.assertNotIn("private-output", coach_prompt)
            self.assertNotIn("private-value", coach_prompt)
            self.assertIn("TOKEN=[REDACTED]", coach_prompt)
            self.assertNotIn("do-not-share", coach_prompt)
            self.assertNotIn("Repair only this retry", coach_prompt)
            worker_prompt = calls[1][1]
            self.assertIn("Check the response count before adding another operation.", worker_prompt)
            self.assertIn("OPERATOR GUIDANCE (new-run note", worker_prompt)
            self.assertIn("OPERATOR CORRECTION (this milestone and attempt only", worker_prompt)
            self.assertIn("prioritize that in-scope operator correction", worker_prompt)
            self.assertIn("make a small focused edit as soon as the public evidence supports one", worker_prompt)
            self.assertIn("do not force a meaningless edit", worker_prompt)
            self.assertNotIn('"guidance_note"', worker_prompt)

            rows = [json.loads(line) for line in (root / "model-sessions.jsonl").read_text().splitlines()]
            self.assertEqual(rows[0]["purpose"], "diagnostic-coach")
            self.assertEqual(rows[0]["coach_status"], "received")
            self.assertEqual(rows[0]["coach_note"], "Check the response count before adding another operation.")
            self.assertEqual(rows[0]["coach_provenance"],
                             "OpenCode coach role; read-only owned-file context; advisory only")
            self.assertEqual(rows[1]["coach_session_id"], "coach-session")
            self.assertEqual(rows[1]["coach_for_worker_attempt"], 2)
            self.assertEqual(rows[1]["coach_note"], rows[0]["coach_note"])
            self.assertTrue(rows[1]["operator_guidance_applied"])
            self.assertTrue(rows[1]["operator_correction_applied"])
            self.assertEqual(rows[1]["operator_correction_source"], "resume-milestone")

    def test_coach_is_skipped_without_retry_evidence_or_when_disabled(self):
        for config, attempt, evidence, expected in (
            ({}, 1, self._diagnostic(), "not-applicable"),
            ({}, 2, self._diagnostic("accepted_snapshot"), "not-applicable"),
            ({"coaching": False}, 2, self._diagnostic(), "disabled"),
        ):
            with self.subTest(expected=expected, attempt=attempt):
                with TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    (root / "service.py").write_text("value = 1\n")
                    roles = []

                    def call(role, prompt, capsule, attempt, **kwargs):
                        roles.append(role)
                        return {"exit_code": 0}

                    bridge = AgentBridge(call, root, config=config)
                    bridge.implement(self._milestone(), root, evidence, attempt)
                    self.assertEqual(roles, ["worker"])
                    row = json.loads((root / "model-sessions.jsonl").read_text().splitlines()[-1])
                    self.assertEqual(row["coach_status"], expected)

    def test_coach_failure_and_symlink_context_fail_open_to_worker(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside.py"
            outside.write_text("private = True\n")
            project = root / "project"
            project.mkdir()
            (project / "service.py").symlink_to(outside)
            roles = []

            def call(role, prompt, capsule, attempt, **kwargs):
                roles.append(role)
                if role == "coach":
                    self.fail("Coach must reject symlink context before invocation")
                return {"exit_code": 0}

            bridge = AgentBridge(call, project)
            result = bridge.implement(self._milestone(), project, self._diagnostic(), 2)
            self.assertEqual(result["exit_code"], 0)
            self.assertEqual(roles, ["worker"])
            row = json.loads((project / "model-sessions.jsonl").read_text().splitlines()[-1])
            self.assertEqual(row["coach_status"], "context-unavailable")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "service.py").write_text("value=1\n")
            roles = []

            def call(role, prompt, capsule, attempt, **kwargs):
                roles.append(role)
                if role == "coach":
                    raise RuntimeError("coach unavailable")
                return {"exit_code": 0}

            bridge = AgentBridge(call, root)
            result = bridge.implement(self._milestone(), root, self._diagnostic(), 2)
            self.assertEqual(result["exit_code"], 0)
            self.assertEqual(roles, ["coach", "worker"])
            rows = [json.loads(line) for line in (root / "model-sessions.jsonl").read_text().splitlines()]
            self.assertEqual(rows[0]["coach_status"], "call-failed")
            self.assertEqual(rows[1]["coach_status"], "call-failed")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "service.py").write_text("value=1\n")
            worker_prompts = []

            def failed_session(role, prompt, capsule, attempt, **kwargs):
                if role == "coach":
                    return {"text": "Do not use this failed response.", "exit_code": 1}
                worker_prompts.append(prompt)
                return {"exit_code": 0}

            AgentBridge(failed_session, root).implement(
                self._milestone(), root, self._diagnostic(), 2,
            )
            self.assertNotIn("Do not use this failed response.", worker_prompts[0])
            rows = [json.loads(line) for line in (root / "model-sessions.jsonl").read_text().splitlines()]
            self.assertEqual(rows[0]["coach_status"], "call-failed")
            self.assertNotIn("coach_note", rows[0])

    def test_guidance_notes_are_bounded_again_at_agent_boundary(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "service.py").write_text("value=1\n")
            seen = []

            def call(role, prompt, capsule, attempt, **kwargs):
                if role == "worker":
                    seen.append(prompt)
                return {"exit_code": 0}

            long_note = "é" * GUIDANCE_NOTE_MAX_BYTES
            bridge = AgentBridge(call, root, config={"guidance_note": long_note})
            bridge.implement(self._milestone(), root, [], 1)
            applied = seen[0].split("OPERATOR GUIDANCE (new-run note; advisory):\n", 1)[1]
            applied_line = applied.split("\n\n", 1)[0]
            self.assertLessEqual(len(applied_line.encode("utf-8")), GUIDANCE_NOTE_MAX_BYTES)
            self.assertNotIn("make a small focused edit as soon as the public evidence supports one", seen[0])

    def test_declared_jsonl_cli_rejects_private_helper_checker_with_bounded_retry(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run"
            run_dir.mkdir()
            goal = "Repair reconcile.py and preserve its dependency-free JSONL interface."
            milestone = {"id": "repair-cli", "description": "Keep the public JSONL interface working",
                         "owns": ["reconcile.py"], "depends_on": [], "check_ids": ["jsonl-check"]}
            plan = {"version": 1, "checks": [], "milestones": [milestone]}
            helper_checker = (
                "import os,sys\nsys.path.insert(0, os.environ['HARNESS_PROJECT_DIR'])\n"
                "import reconcile\nrows=[{'op':'count'}]\nassert reconcile.reconcile(rows) == [{'count':1}]\n"
            )
            responses = iter([
                {"id": "jsonl-check", "python": helper_checker},
                {"id": "jsonl-check", "jsonl": {"entry": "reconcile.py", "cases": [
                    {"request": {"op": "count"}, "expect": {"count": 1}},
                ]}},
            ])
            prompts = []

            def call(role, prompt, capsule, attempt, **kwargs):
                prompts.append(prompt)
                return {"text": json.dumps(next(responses))}

            checks = AgentBridge(call, run_dir).author_checks(goal, plan, root)
            self.assertEqual(len(checks), 1)
            self.assertEqual(checks[0]["host_provenance"], {"kind": "generated-jsonl", "version": 1})
            self.assertEqual(len(prompts), 2)
            self.assertIn("exercise the owned Python program through its public stdin/stdout CLI", prompts[1])
            self.assertIn(goal, prompts[1])

    def test_jsonl_checker_boundary_allows_public_api_and_real_cli_invocations(self):
        helper_source = (
            "import reconcile\nrows=[]\nresult=reconcile.reconcile(rows)\n"
        )
        milestone = {"owns": ["src/reconcile.py"]}
        declared_cli_goal = "Preserve the JSONL interface in src/reconcile.py."
        with self.assertRaisesRegex(ValueError, "public stdin/stdout CLI"):
            _normalize_critic_check(
                {"id": "check", "python": helper_source}, "check",
                goal=declared_cli_goal, milestone=milestone,
            )

        public_api_goal = "Expose reconcile(rows) as the public function API and preserve the JSONL interface."
        allowed = _normalize_critic_check(
            {"id": "check", "python": helper_source}, "check",
            goal=public_api_goal, milestone=milestone,
        )
        self.assertEqual(allowed["id"], "check")

        library_goal = "Implement a non-CLI library module with JSONL interface metadata."
        allowed = _normalize_critic_check(
            {"id": "check", "python": helper_source}, "check",
            goal=library_goal, milestone=milestone,
        )
        self.assertEqual(allowed["id"], "check")

        combined_goal = "Expose a public API and CLI with a JSONL interface in reconcile.py."
        allowed = _normalize_critic_check(
            {"id": "check", "python": helper_source}, "check",
            goal=combined_goal, milestone=milestone,
        )
        self.assertEqual(allowed["id"], "check")

        subprocess_source = (
            "import os, subprocess as sp, sys\n"
            "sp.run([sys.executable, os.path.join(os.environ['HARNESS_PROJECT_DIR'], 'src/reconcile.py')], "
            "input='{}\\n', text=True, capture_output=True, timeout=4)\n"
        )
        for goal in (
            declared_cli_goal,
            "Expose a public API and CLI with the JSONL interface in src/reconcile.py.",
            "Implement a non-CLI module that uses JSONL interface metadata.",
        ):
            with self.subTest(goal=goal):
                result = _normalize_critic_check(
                    {"id": "check", "python": subprocess_source}, "check",
                    goal=goal, milestone=milestone,
                )
                self.assertEqual(result["id"], "check")

    def test_jsonl_cli_wording_aliases_and_legacy_python_envelopes_are_guarded(self):
        source = "import reconcile\nrows=[]\nresult=reconcile.reconcile(rows)\n"
        milestone = {"owns": ["reconcile.py"]}
        goals = (
            "Repair reconcile.py as a public JSONL CLI.",
            "Repair the public JSONL command-line program in reconcile.py.",
            "Keep the CLI that reads one JSONL request per line in reconcile.py.",
            "Preserve reconcile.py's JSONL behavior on public stdin and stdout.",
        )
        response_forms = (
            lambda goal: {"id": "check", "python": source},
            lambda goal: {"checks": [{
                "id": "check", "argv": ["python3", "{check_dir}/verify.py"],
                "files": {"{check_dir}/verify.py": source},
            }]},
            lambda goal: {
                "id": "check", "argv": ["python3", "{check_dir}/verify.py"],
                "files": {"{check_dir}/verify.py": source},
            },
        )
        for goal in goals:
            for response_factory in response_forms:
                with self.subTest(goal=goal, response=response_factory.__code__.co_firstlineno):
                    with self.assertRaisesRegex(ValueError, "public stdin/stdout CLI"):
                        _normalize_critic_check(response_factory(goal), "check",
                                               goal=goal, milestone=milestone)

        node_check = {"id": "check", "argv": ["node", "{check_dir}/verify.cjs"],
                      "files": {"{check_dir}/verify.cjs": "process.stdout.write('ok')"}}
        allowed = _normalize_critic_check(
            node_check, "check", goal=goals[0], milestone=milestone,
        )
        self.assertEqual(allowed["argv"][0], "node")


if __name__ == "__main__":
    unittest.main()
