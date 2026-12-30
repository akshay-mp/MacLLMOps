"""Offline tests for Modal worker isolation and SDK process adapters."""

from __future__ import annotations

import base64
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from pi_modal.modal_worker import (
    ModalEpisodeRunner,
    _ModalPipeReader,
    _ModalPipeWriter,
    _run_modal_process,
    validate_inference_lease,
)
from pi_modal.modal_serving import issue_inference_lease


_MODEL = "qwen38-pi-candidate"


def _lease(model=_MODEL):
    now = datetime.now(timezone.utc)
    return issue_inference_lease(
        b"test-only-lease-secret-with-32-bytes-minimum",
        now + timedelta(minutes=5), [model], now + timedelta(hours=1),
    ).token


class _Reader:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    def __iter__(self):
        return iter(self.chunks)

    def close(self):
        pass


class _Writer:
    def __init__(self):
        self.data = bytearray()
        self.eof = False

    def write(self, value):
        self.data.extend(value)

    def drain(self):
        pass

    def write_eof(self):
        self.eof = True


class _FakeProcess:
    def __init__(self, args, cwd, **kwargs):
        self.cwd = cwd
        args = list(args)
        if args and args[0] == "python":
            args[0] = sys.executable
        completed = subprocess.run(args, cwd=cwd, capture_output=True, text=False, check=False)
        self._code = completed.returncode
        self.stdout = _Reader([completed.stdout])
        self.stderr = _Reader([completed.stderr])

    @property
    def returncode(self):
        raise RuntimeError("Modal returncode is unavailable until wait completes")

    def wait(self):
        return self._code

    def poll(self):
        return self._code


class _FakeFilesystem:
    def __init__(self, sandbox):
        self.sandbox = sandbox

    def _local(self, remote):
        path = Path(remote)
        if path.is_absolute():
            return self.sandbox.root / str(path).lstrip("/")
        return self.sandbox.root / path

    def copy_from_local(self, local, remote):
        target = self._local(remote)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(local).read_bytes())

    def make_directory(self, remote):
        self._local(remote).mkdir(parents=True, exist_ok=True)

    def remove(self, remote):
        self._local(remote).unlink()


class _FakeSandbox:
    def __init__(self, options):
        self.options = options
        self.root = Path(tempfile.mkdtemp(prefix="fake-modal-sandbox-"))
        self.filesystem = _FakeFilesystem(self)
        self.terminated = False
        self.root.joinpath("workspace").mkdir()

    def _path(self, value):
        return self.root / str(value).lstrip("/")

    def exec(self, *args, **kwargs):
        args = list(args)
        cwd = self._path(kwargs.get("workdir", "/"))
        cwd.mkdir(parents=True, exist_ok=True)
        if args[:2] == ["sleep", "infinity"]:
            return _FakeProcess([sys.executable, "-c", "pass"], cwd)
        if len(args) >= 3 and args[0] in {"python", "python3"} and args[1] == "-c" and "zipfile.ZipFile" in args[2]:
            archive = self._path("/tmp/checkout.zip")
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(self._path("/workspace"))
            return _FakeProcess([sys.executable, "-c", "pass"], cwd)
        if len(args) >= 3 and args[0] in {"python", "python3"} and args[1] == "-c" and "import base64" in args[2]:
            script = args[2].replace(
                'os.open("/", os.O_RDONLY | os.O_DIRECTORY)',
                f'os.open({str(self.root)!r}, os.O_RDONLY | os.O_DIRECTORY)',
            )
            return _FakeProcess([sys.executable, "-c", script, *args[3:]], cwd)
        if (len(args) >= 7 and args[0] in {"python", "python3"} and args[1] == "-c"
                and "baseline_inventory_changed" in args[2]):
            args[3] = str(self._path(args[3]))
            args[4] = str(self._path(args[4]))
            return _FakeProcess(args, cwd)
        actual = args[:]
        if actual and actual[0] in {"python", "python3"}:
            actual[0] = sys.executable
        for index, value in enumerate(actual[1:], start=1):
            if value.startswith("/"):
                actual[index] = str(self._path(value))
        return _FakeProcess(actual, cwd, env=kwargs.get("env"))

    def terminate(self, wait=False):
        self.terminated = True


class _FakeModal:
    class Sandbox:
        factory = None

        @classmethod
        def create(cls, *args, **kwargs):
            result = _FakeSandbox(kwargs)
            cls.instances.append(result)
            return result

    def __init__(self):
        self.instances = []
        self.Sandbox.factory = self
        self.Sandbox.instances = []


class ModalWorkerTests(unittest.TestCase):
    def test_modal_process_uses_sdk_shaped_streams_and_captures_stderr(self):
        class Sandbox:
            def exec(self, *args, **kwargs):
                return _FakeProcess(args, kwargs["workdir"])

        result = _run_modal_process(
            Sandbox(), ["python", "-c", "import sys; print('ok'); print('diagnostic', file=sys.stderr)"],
            cwd="/tmp", timeout_seconds=10,
        )
        self.assertTrue(result["passed"])
        self.assertIn("ok", result["stdout"])
        self.assertIn("diagnostic", result["stderr"])
        self.assertFalse(result["timed_out"])

    def test_modal_stream_adapters_supply_popen_readline_and_flush(self):
        reader = _ModalPipeReader(_Reader([b'{"a":', b"1}\n", b"last"]))
        self.assertEqual(reader.readline(), b'{"a":1}\n')
        self.assertEqual(reader.readline(), b"last")
        writer = _Writer()
        adapted = _ModalPipeWriter(writer)
        self.assertEqual(adapted.write(b"hello"), 5)
        adapted.flush()
        adapted.close()
        self.assertEqual(writer.data, b"hello")
        self.assertTrue(writer.eof)

    def test_episode_uses_separate_blocked_verifier_and_returns_safe_artifact(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            root.mkdir()
            (root / "main.py").write_text("before\n", encoding="utf-8")
            verifier = Path(temporary) / "private-grader.py"
            verifier.write_text("print('PRIVATE ORACLE VALUE')\n", encoding="utf-8")
            sdk = _FakeModal()

            def workflow_runner(*, task, workspace, check_runner, **kwargs):
                self.assertNotIn("verifier_path", task)
                self.assertEqual(kwargs["pi_executable"], ("pi",))
                self.assertEqual(task["verifier"], ["python", "{check_dir}/private-grader.py"])
                worker = sdk.Sandbox.instances[0]
                source = worker._path("/workspace/main.py")
                source.write_text("after\n", encoding="utf-8")
                # The remote runner executes one real Modal-shaped public check.
                public = check_runner(task["public_check"], cwd=workspace, timeout_seconds=5)
                self.assertTrue(public["passed"])
                coach_note = kwargs["coach"]({"changed_files": []})
                self.assertEqual(coach_note, "inspect the edited module")
                final = check_runner(task["verifier"], cwd=workspace, timeout_seconds=5)
                return {
                    "task_id": task["task_id"], "first_pass": False,
                    "verified": final["passed"], "coach_used": bool(coach_note),
                    "generated_tokens": 12, "status": "verified",
                    "error": None, "events": [{"type": "tool_result", "toolName": "edit"}],
                    "provider_request_intervals": [{"start_monotonic": 10.0,
                                                     "end_monotonic": 12.0,
                                                     "duration_seconds": 2.0}],
                    "public_checks": [public],
                }

            runner = ModalEpisodeRunner(
                app=object(), image=object(), endpoint_domains=["worker.modal.run"], modal_sdk=sdk,
                workflow_runner=workflow_runner,
            )
            receipt = runner.run(
                task={
                    "task_id": "task-1", "prompt": "Repair the function",
                    "owned_paths": ["main.py"],
                    "public_check": ["python", "-c", "print('public diagnostic')"],
                    "verifier": ["python", "{check_dir}/private-grader.py"],
                    "verifier_path": str(verifier),
                    "verifier_sha256": hashlib.sha256(verifier.read_bytes()).hexdigest(),
                },
                workspace=root, model=_MODEL, base_url="https://worker.modal.run/v1",
                api_key=_lease(), coach=lambda context: "inspect the edited module",
                timeout_seconds=30, max_cost_usd=1.0,
            )
            self.assertTrue(receipt["verified"], receipt)
            self.assertEqual(receipt["artifact"]["files"], {"main.py": "after\n"})
            self.assertEqual(receipt["tool_outcomes"][0]["toolName"], "edit")
            self.assertEqual(receipt["provider_request_intervals"][0]["duration_seconds"], 2.0)
            self.assertFalse(receipt["cost_measured"])
            self.assertFalse(receipt["cost_cap_enforced"])
            self.assertNotIn("PRIVATE ORACLE VALUE", repr(receipt))
            self.assertEqual(len(sdk.Sandbox.instances), 2)
            actor, verifier_box = sdk.Sandbox.instances
            self.assertEqual(actor.options["outbound_domain_allowlist"], ["worker.modal.run"])
            self.assertEqual(actor.options["cpu"], (1, 2))
            self.assertEqual(actor.options["memory"], (2048, 4096))
            self.assertLessEqual(actor.options["timeout"], 60)
            self.assertFalse(actor.options["block_network"])
            self.assertTrue(verifier_box.options["block_network"])
            self.assertFalse((actor._path("/workspace") / "private-grader.py").exists())
            self.assertTrue(actor.terminated)
            self.assertTrue(verifier_box.terminated)

    def test_actor_symlink_cannot_redirect_allowlisted_artifact(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            root.mkdir()
            sdk = _FakeModal()
            runner = ModalEpisodeRunner(
                app=object(), image=object(), endpoint_domains=["worker.modal.run"],
                modal_sdk=sdk, workflow_runner=lambda **kwargs: {},
            )
            worker = _FakeSandbox({"block_network": False})
            agent = worker._path("/tmp/pi-modal-agent")
            agent.mkdir(parents=True)
            secret = agent / "models.json"
            secret.write_text("pim1.private-token-value", encoding="utf-8")
            (worker._path("/workspace") / "main.py").symlink_to(secret)
            with self.assertRaisesRegex(RuntimeError, "symlink"):
                runner._artifact(worker, "main.py", Path(temporary) / "artifact")

    def test_rejects_workspace_proxy_token_before_cloud_sandbox_creation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            root.mkdir()
            verifier = Path(temporary) / "grader.py"
            verifier.write_text("pass\n", encoding="utf-8")
            sdk = _FakeModal()
            runner = ModalEpisodeRunner(app=object(), image=object(), endpoint_domains=["app.modal.run"], modal_sdk=sdk,
                                        workflow_runner=lambda **kwargs: {})
            result = runner.run(
                task={"task_id": "safe", "prompt": "Do work", "owned_paths": ["a.py"],
                      "public_check": ["python", "-c", "pass"],
                      "verifier": ["python", "{check_dir}/grader.py"],
                      "verifier_path": str(verifier),
                      "verifier_sha256": hashlib.sha256(verifier.read_bytes()).hexdigest()},
                workspace=root, model=_MODEL, base_url="https://app.modal.run/v1",
                api_key="wk-workspace.ws-proxy-token", max_cost_usd=1.0,
            )
            self.assertEqual(result["status"], "error")
            self.assertEqual(sdk.Sandbox.instances, [])

    def test_training_capture_uses_exact_modal_host_and_separate_verifier(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            root.mkdir()
            (root / "main.py").write_text("before\n", encoding="utf-8")
            verifier = Path(temporary) / "private-grader.py"
            sidecar = Path(temporary) / "private-regression-tests.patch"
            sidecar.write_text("private test labels and patch data\n", encoding="utf-8")
            verifier.write_text(
                "from pathlib import Path\n"
                "assert Path(__file__).with_name('private-regression-tests.patch').read_text() == 'private test labels and patch data\\n'\n"
                "print('PRIVATE ORACLE VALUE')\n",
                encoding="utf-8",
            )
            sdk = _FakeModal()
            session_id = "0123456789abcdef0123456789abcdef"

            def workflow_runner(*, task, workspace, model, base_url, api_key,
                                check_runner, **kwargs):
                self.assertEqual(base_url, "https://capture.example.modal.host/v1")
                self.assertEqual(api_key, session_id)
                self.assertEqual(model, _MODEL)
                self.assertNotIn("verifier_path", task)
                self.assertNotIn("PRIVATE ORACLE VALUE", repr(task))
                worker = sdk.Sandbox.instances[0]
                (worker._path("/workspace/main.py")).write_text("after\n", encoding="utf-8")
                public = check_runner(task["public_check"], cwd=workspace, timeout_seconds=5)
                trusted = check_runner(task["verifier"], cwd=workspace, timeout_seconds=5)
                return {
                    "task_id": task["task_id"], "first_pass": public["passed"],
                    "verified": trusted["passed"], "coach_used": False,
                    "first_turn_settled": True,
                    "generated_tokens": 9,
                    "status": "verified" if trusted["passed"] else "rejected",
                    "events": [], "public_checks": [public],
                }

            runner = ModalEpisodeRunner(
                app=object(), image=object(), endpoint_domains=["capture.example.modal.host"],
                modal_sdk=sdk, workflow_runner=workflow_runner, capture_session_mode=True,
                allow_real_repo_workspaces=True,
            )
            receipt = runner.run_training_episode(
                task={
                    "task_id": "train-1", "prompt": "Repair the function", "owned_paths": ["main.py"],
                    "public_check": ["python3", "-c", "print('public')"],
                    "verifier": {"argv": ["python3", "{check_dir}/private-grader.py"],
                                 "path": str(verifier),
                                 "sha256": hashlib.sha256(verifier.read_bytes()).hexdigest()},
                    "verifier_assets": [{
                        "path": str(sidecar), "name": sidecar.name,
                        "sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest(),
                    }],
                },
                workspace=root, model=_MODEL,
                capture_base_url="https://capture.example.modal.host",
                capture_session_id=session_id, timeout_seconds=30,
            )
            self.assertEqual(receipt["status"], "verified")
            self.assertTrue(receipt["verified"])
            self.assertTrue(receipt["first_pi_prompt_settled"])
            self.assertEqual(receipt["pi_prompt_count"], 1)
            self.assertEqual(receipt["credential_scope"], "openenv_episode_session")
            self.assertEqual(receipt["capture_endpoint_host"], "capture.example.modal.host")
            self.assertEqual(receipt["artifact"]["files"], {"main.py": "after\n"})
            self.assertNotIn("PRIVATE ORACLE VALUE", repr(receipt))
            self.assertEqual(len(sdk.Sandbox.instances), 2)
            actor, verifier_box = sdk.Sandbox.instances
            self.assertEqual(actor.options["outbound_domain_allowlist"], ["capture.example.modal.host"])
            self.assertFalse(actor.options["block_network"])
            self.assertTrue(verifier_box.options["block_network"])
            self.assertFalse((actor._path("/workspace") / "private-grader.py").exists())
            self.assertFalse((actor._path("/workspace") / sidecar.name).exists())
            self.assertEqual(
                (verifier_box._path("/trusted") / sidecar.name).read_text(),
                "private test labels and patch data\n",
            )

    def test_real_repo_scope_captures_new_source_files_and_enforces_post_edit_limit(self):
        for max_files, expected_status, expected_scope_pass in (
            (2, "verified", True),
            (1, "rejected", False),
        ):
            with self.subTest(max_files=max_files), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "source"
                (root / "pkg" / "core").mkdir(parents=True)
                (root / "pkg" / "core" / "core.py").write_text("value = 1\n", encoding="utf-8")
                verifier = Path(temporary) / "private-grader.py"
                verifier.write_text(
                    "from pathlib import Path\n"
                    "assert (Path.cwd() / 'pkg' / 'new' / 'new.py').read_text() == 'value = 2\\n'\n",
                    encoding="utf-8",
                )
                sdk = _FakeModal()

                def workflow_runner(*, task, workspace, check_runner, **kwargs):
                    actor = sdk.Sandbox.instances[0]
                    (actor._path("/workspace/pkg/new/new.py")).parent.mkdir(parents=True, exist_ok=True)
                    (actor._path("/workspace/pkg/new/new.py")).write_text("value = 2\n", encoding="utf-8")
                    public = check_runner(task["public_check"], cwd=workspace, timeout_seconds=5)
                    verified = check_runner(task["verifier"], cwd=workspace, timeout_seconds=5)
                    return {
                        "task_id": task["task_id"], "first_pass": public["passed"],
                        "verified": verified["passed"], "coach_used": False,
                        "first_turn_settled": True, "generated_tokens": 2,
                        "status": "verified" if verified["passed"] else "rejected",
                        "events": [], "public_checks": [public],
                    }

                runner = ModalEpisodeRunner(
                    app=object(), image=object(), endpoint_domains=["scope.example.modal.host"],
                    modal_sdk=sdk, workflow_runner=workflow_runner, capture_session_mode=True,
                    allow_real_repo_workspaces=True,
                )
                receipt = runner.run_training_episode(
                    task={
                        "task_id": "new-source-file", "prompt": "Add a production source module.",
                        "owned_paths": ["pkg/**/*.py"],
                        "source_scope": {
                            "include": ["pkg/**/*.py"],
                            "exclude": ["pkg/tests/**"],
                            "max_files": max_files,
                        },
                        "workspace_max_bytes": 64_000_000,
                        "public_check": ["python3", "-c", "pass"],
                        "verifier": {
                            "argv": ["python3", "{check_dir}/private-grader.py"],
                            "path": str(verifier),
                            "sha256": hashlib.sha256(verifier.read_bytes()).hexdigest(),
                        },
                    },
                    workspace=root, model=_MODEL,
                    capture_base_url="https://scope.example.modal.host",
                    capture_session_id="0123456789abcdef0123456789abcdef",
                    timeout_seconds=30,
                )
                self.assertEqual(receipt["status"], expected_status, receipt)
                scope = receipt["source_scope_outcome"]
                self.assertEqual(scope["changed_source_files"], ["pkg/new/new.py"])
                self.assertEqual(scope["scope_file_count"], 2)
                self.assertEqual(scope["max_files"], max_files)
                self.assertEqual(scope["max_files_exceeded"], not expected_scope_pass)
                self.assertEqual(scope["passed"], expected_scope_pass)
                self.assertEqual(receipt["artifact"]["files"], {"pkg/new/new.py": "value = 2\n"})

    def test_training_capture_requires_opt_in_exact_host_and_episode_key(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            root.mkdir()
            task = {"task_id": "x", "prompt": "x", "owned_paths": ["main.py"],
                    "public_check": ["python3", "-c", "pass"],
                    "verifier": {"argv": ["python3", "{check_dir}/grader.py"],
                                 "path": "unused", "sha256": "0" * 64}}
            for options, url, key in (
                ({}, "https://capture.example.modal.host", "0" * 32),
                ({"capture_session_mode": True}, "https://capture.example.modal.run", "0" * 32),
                ({"capture_session_mode": True}, "https://capture.example.modal.host", "wk-workspace-token"),
                ({"capture_session_mode": True}, "https://capture.example.modal.host", "short"),
            ):
                runner = ModalEpisodeRunner(
                    app=object(), image=object(), endpoint_domains=["capture.example.modal.host"],
                    modal_sdk=_FakeModal(), workflow_runner=lambda **kwargs: {}, **options,
                )
                with self.assertRaises(ValueError):
                    runner.run_training_episode(
                        task=task, workspace=root, model=_MODEL, capture_base_url=url,
                        capture_session_id=key, timeout_seconds=30,
                    )

    def test_worker_sandbox_is_reaped_when_episode_raises(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            root.mkdir()
            (root / "main.py").write_text("pass\n", encoding="utf-8")
            verifier = Path(temporary) / "grader.py"
            verifier.write_text("pass\n", encoding="utf-8")
            sdk = _FakeModal()

            def timed_out(**kwargs):
                raise TimeoutError("synthetic controller deadline")

            runner = ModalEpisodeRunner(
                app=object(), image=object(), endpoint_domains=["worker.modal.run"],
                modal_sdk=sdk, workflow_runner=timed_out,
            )
            result = runner.run(
                task={"task_id": "timeout", "prompt": "Work", "owned_paths": ["main.py"],
                      "public_check": ["python3", "-c", "pass"],
                      "verifier": ["python3", "{check_dir}/grader.py"],
                      "verifier_path": str(verifier),
                      "verifier_sha256": hashlib.sha256(verifier.read_bytes()).hexdigest()},
                workspace=root, model=_MODEL, base_url="https://worker.modal.run/v1",
                api_key=_lease(), timeout_seconds=30,
            )
            self.assertEqual(result["status"], "error")
            self.assertEqual(len(sdk.Sandbox.instances), 1)
            self.assertTrue(sdk.Sandbox.instances[0].terminated)


if __name__ == "__main__":
    unittest.main()
