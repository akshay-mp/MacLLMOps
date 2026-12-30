import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pi_modal.tasks import (
    freeze_manifest,
    get_task,
    load_manifest,
    public_episode,
    qualify_task,
    select_sources,
    validate_manifest,
    verify_verifier,
    workspace_digest,
)


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_MANIFEST = ROOT / "fixtures/pi_modal/manifest.json"
FIXTURE_REPO = ROOT / "fixtures/pi_modal/basic_repo"
VERIFIER_SOURCE = (
    "from normalizer import normalize_email\n"
    "assert normalize_email('  Ada@Example.COM  ') == 'ada@example.com'\n"
)


def load_fixture():
    return load_manifest(FIXTURE_MANIFEST, repository_root=FIXTURE_REPO,
                         agent_workspace=FIXTURE_REPO, verifier_root=FIXTURE_MANIFEST.parent)


def repin(manifest):
    return freeze_manifest({key: value for key, value in manifest.items() if key != "frozen_hash"})


class TaskManifestTests(unittest.TestCase):
    def test_fixture_loads_as_one_real_task_and_public_projection_hides_oracle(self):
        manifest = load_fixture()
        self.assertEqual(len(manifest["tasks"]), 1)
        task = get_task(manifest, "email-normalization-001")
        episode = public_episode(task)
        self.assertEqual(set(episode), {"task_id", "prompt", "owned_paths", "public_check"})
        self.assertNotIn("verifier", episode)
        self.assertNotIn("private", json.dumps(episode).lower())
        self.assertEqual(task["revision"]["content_sha256"], workspace_digest(FIXTURE_REPO))


    def test_content_pin_and_verifier_bytes_are_checked(self):
        manifest = load_fixture()
        raw_manifest = json.loads(FIXTURE_MANIFEST.read_text())
        self.assertEqual(validate_manifest(
            raw_manifest, repository_root=FIXTURE_REPO, agent_workspace=FIXTURE_REPO,
            manifest_path=FIXTURE_MANIFEST,
        )["frozen_hash"], manifest["frozen_hash"])
        with tempfile.TemporaryDirectory() as directory:
            verifier = Path(directory) / "trusted" / "basic_repo_verifier.py"
            verifier.parent.mkdir()
            verifier.write_text(VERIFIER_SOURCE)
            task = copy.deepcopy(manifest["tasks"][0])
            task["verifier"]["path"] = str(verifier)
            task["verifier"]["sha256"] = hashlib.sha256(VERIFIER_SOURCE.encode()).hexdigest()
            self.assertEqual(verify_verifier(task), str(verifier.resolve()))
            verifier.write_text("# changed verifier\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify_verifier(task)


    def test_manifest_rejects_unsafe_task_data(self):
        cases = [
            (lambda m: m["tasks"][0].update(owned_paths=["../secret.py"]), "safe project-relative"),
            (lambda m: m["tasks"][0].update(split="holdout"), "split must"),
            (lambda m: m["tasks"][0]["verifier"].update(path=str(FIXTURE_REPO / "private.py")), "outside the agent workspace"),
            (lambda m: m["tasks"][0]["public_check"].update(argv=["python", str(FIXTURE_MANIFEST.parent / "private/basic_repo_verifier.py")]), "leaks private verifier"),
        ]
        for mutate, message in cases:
            with self.subTest(message=message):
                manifest = copy.deepcopy(load_fixture())
                mutate(manifest)
                with self.assertRaisesRegex(ValueError, message):
                    validate_manifest(repin(manifest), manifest_path=FIXTURE_MANIFEST,
                                      agent_workspace=FIXTURE_REPO, repository_root=FIXTURE_REPO)


    def test_manifest_rejects_duplicate_ids_and_family_split_leakage(self):
        manifest = copy.deepcopy(load_fixture())
        duplicate = copy.deepcopy(manifest["tasks"][0])
        manifest["tasks"].append(duplicate)
        with self.assertRaisesRegex(ValueError, "duplicate task_id"):
            validate_manifest(repin(manifest), manifest_path=FIXTURE_MANIFEST,
                              agent_workspace=FIXTURE_REPO, repository_root=FIXTURE_REPO)

        manifest = copy.deepcopy(load_fixture())
        second = copy.deepcopy(manifest["tasks"][0])
        second["task_id"] = "email-normalization-002"
        second["family"] = "address-validation"
        second["split"] = "final"
        manifest["tasks"].append(second)
        with self.assertRaisesRegex(ValueError, "repository leakage"):
            validate_manifest(repin(manifest), manifest_path=FIXTURE_MANIFEST,
                              agent_workspace=FIXTURE_REPO, repository_root=FIXTURE_REPO)


    def test_load_manifest_rejects_duplicate_json_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text('{"version":1,"version":1,"frozen_hash":"' + "0" * 64 + '","tasks":[]}')
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                load_manifest(path, agent_workspace=Path(directory), verifier_root=Path(directory))


    def test_selector_caps_supplied_sources_at_200_with_120_80_and_80_20_mix(self):
        rows = [
            {"task_id": f"task-{index:03d}", "difficulty": "long" if index % 5 == 0 else "bounded"}
            for index in range(250)
        ]
        selection = select_sources(rows)
        self.assertEqual(selection["available"], 250)
        self.assertEqual(selection["selected_count"], 200)
        self.assertEqual(len(selection["initial"]), 120)
        self.assertEqual(len(selection["reserve"]), 80)
        self.assertEqual(len({*selection["initial"], *selection["reserve"]}), 200)
        self.assertEqual(sum(row["difficulty"] == "long" for row in selection["selected"][:120]), 24)
        self.assertEqual(sum(row["difficulty"] == "long" for row in selection["selected"][120:]), 16)
        late_long_rows = [
            {"task_id": f"task-{index:03d}", "difficulty": "long" if index >= 200 else "bounded"}
            for index in range(250)
        ]
        balanced = select_sources(late_long_rows)
        self.assertEqual(sum(row["difficulty"] == "long" for row in balanced["selected"]), 40)
        short = select_sources(rows[:17])
        self.assertEqual(short["selected_count"], 17)
        self.assertEqual(len(short["initial"]), 17)
        self.assertEqual(short["reserve"], [])


    def test_qualification_receipt_requires_starter_reference_negative_and_repeatability(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "agent-work"
            shutil.copytree(FIXTURE_REPO, workspace)
            task = load_fixture()["tasks"][0]

            def apply_correct(stage, _task):
                source = (stage / "normalizer.py").read_text()
                (stage / "normalizer.py").write_text(source.replace("return value", "return value.strip().lower()"))

            def apply_wrong(stage, _task):
                (stage / "normalizer.py").write_text("def normalize_email(value):\n    return value.upper()\n")

            def runner(argv, stage):
                source = (stage / "normalizer.py").read_text()
                self.assertIn(argv[0], {"python3", "private-check"})
                return "return value.strip().lower()" in source

            receipt = qualify_task(
                task, workspace=workspace, runner=runner,
                reference_apply=apply_correct, negative_apply=apply_wrong,
                verifier_root=FIXTURE_MANIFEST.parent,
            )
            self.assertIs(receipt["qualified"], True)
            self.assertEqual(receipt["phases"], {
                "starter_fails": True,
                "reference_public_succeeds": True,
                "reference_verifier_succeeds": True,
                "negative_public_fails": True,
                "negative_verifier_fails": True,
                "replay_passes": True,
                "replay_deterministic": True,
            })


    def test_qualification_fails_closed_when_reference_does_not_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory) / "agent-work"
            shutil.copytree(FIXTURE_REPO, workspace)
            task = load_fixture()["tasks"][0]

            def correct(stage, _task):
                (stage / "normalizer.py").write_text("def normalize_email(value):\n    return value.strip().lower()\n")

            receipt = qualify_task(
                task, workspace=workspace, runner=lambda _argv, _stage: False,
                reference_apply=correct, negative_apply=lambda *_: None,
                verifier_root=FIXTURE_MANIFEST.parent,
            )
            self.assertIs(receipt["qualified"], False)
            self.assertIs(receipt["phases"]["reference_public_succeeds"], False)
            self.assertIs(receipt["phases"]["negative_public_fails"], True)


    def test_shipped_public_and_verifier_argv_run_from_separate_staging_paths(self):
        task = load_fixture()["tasks"][0]
        clean_env = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / "checkout" / "at-a-different-path"
            stage.parent.mkdir(parents=True)
            shutil.copytree(FIXTURE_REPO, stage)
            check_dir = root / "private-check-runner"
            check_dir.mkdir()
            shutil.copy2(FIXTURE_MANIFEST.parent / "private/basic_repo_verifier.py", check_dir / "basic_repo_verifier.py")

            public_argv = task["public_check"]["argv"]
            private_argv = [arg.replace("{check_dir}", str(check_dir)) for arg in task["verifier"]["argv"]]
            self.assertNotEqual(stage, FIXTURE_REPO)
            starter_public = subprocess.run(public_argv, cwd=stage, env=clean_env, capture_output=True, text=True)
            starter_private = subprocess.run(private_argv, cwd=stage, env=clean_env, capture_output=True, text=True)
            self.assertNotEqual(starter_public.returncode, 0, starter_public.stdout + starter_public.stderr)
            self.assertNotEqual(starter_private.returncode, 0, starter_private.stdout + starter_private.stderr)

            source = stage / "normalizer.py"
            source.write_text(source.read_text().replace("return value", "return value.strip().lower()"))
            reference_public = subprocess.run(public_argv, cwd=stage, env=clean_env, capture_output=True, text=True)
            reference_private = subprocess.run(private_argv, cwd=stage, env=clean_env, capture_output=True, text=True)
            self.assertEqual(reference_public.returncode, 0, reference_public.stdout + reference_public.stderr)
            self.assertEqual(reference_private.returncode, 0, reference_private.stdout + reference_private.stderr)


if __name__ == "__main__":
    unittest.main()
