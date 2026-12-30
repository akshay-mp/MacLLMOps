"""Offline tests for the PDF benchmark's frozen gates and interfaces."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from io import StringIO
from unittest.mock import Mock, patch

HARNESS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS_ROOT))

from harness import pdf_benchmark as pdf


class PdfBenchmarkTests(unittest.TestCase):
    def test_check_ids_are_exact_and_unique(self):
        self.assertEqual(len(pdf.API_CHECK_IDS), 18)
        self.assertEqual(len(set(pdf.API_CHECK_IDS)), 18)
        self.assertEqual(len(pdf.WORKSPACE_CHECK_IDS), 9)
        self.assertEqual(len(set(pdf.WORKSPACE_CHECK_IDS)), 9)

    def test_milestones_are_separate_and_dependency_ordered(self):
        milestones = pdf.milestone_specs()
        self.assertEqual(
            [item["id"] for item in milestones],
            [
                "chart-grounding",
                "unsupported-question-abstention",
                "pdf-browser-flow",
            ],
        )
        self.assertEqual(milestones[0]["depends_on"], [])
        self.assertIn("chart-grounding", milestones[1]["depends_on"])
        self.assertIn("unsupported-question-abstention", milestones[2]["depends_on"])

    def test_trace_requires_bounded_document_grounding(self):
        good = {
            "trace": [
                {"action": "retrieve", "document_id": "doc_a"},
                {"action": "page_read", "document_id": "doc_a", "page": 5},
            ]
        }
        passed, evidence = pdf._trace_check(good, "doc_a")
        self.assertTrue(passed)
        self.assertEqual(evidence["entries"], 2)

        wrong_document = {
            "trace": [{"action": "retrieve", "document_id": "doc_b"}]
        }
        self.assertFalse(pdf._trace_check(wrong_document, "doc_a")[0])

        oversized = {
            "trace": [
                {"action": "page_read", "document_id": "doc_a", "page": 5,
                 "detail": "x" * 201}
            ]
        }
        self.assertFalse(pdf._trace_check(oversized, "doc_a")[0])

        too_long = {
            "trace": [
                {"action": "page_read", "document_id": "doc_a", "page": 5}
                for _ in range(21)
            ]
        }
        self.assertFalse(pdf._trace_check(too_long, "doc_a")[0])

    def test_chart_trace_requires_the_relevant_page_image(self):
        chart_trace = {
            "trace": [
                {"action": "retrieve", "document_id": "doc_a"},
                {"action": "page_image", "document_id": "doc_a", "page": 5},
            ]
        }
        passed, evidence = pdf._trace_check(
            chart_trace, "doc_a", required_page_image=5
        )
        self.assertTrue(passed)
        self.assertEqual(evidence["image_pages"], [5])
        self.assertFalse(
            pdf._trace_check(chart_trace, "doc_a", required_page_image=4)[0]
        )

    def test_citation_requires_expected_physical_page_and_evidence(self):
        good = {"citations": [{"page": 5, "evidence": "Figure 4-1"}]}
        self.assertTrue(pdf._citation_check(good, 5)[0])
        self.assertFalse(pdf._citation_check(good, 4)[0])
        self.assertFalse(
            pdf._citation_check({"citations": [{"page": 5, "evidence": ""}]}, 5)[0]
        )

    def test_image_payload_detection_does_not_need_real_gemma(self):
        payload = json.dumps({
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA"},
                }],
            }]
        }).encode()
        self.assertTrue(pdf._contains_image_payload(payload))
        self.assertFalse(pdf._contains_image_payload(b'{"messages": []}'))

    def test_chart_request_detection_requires_chart_question_text(self):
        chart_request = json.dumps({
            "messages": [{
                "role": "user",
                "content": "On physical page 5, what does Figure 4-1 show for the DE bearing at hour 6?",
            }]
        }).encode()
        self.assertTrue(pdf._contains_chart_question(chart_request))
        self.assertFalse(pdf._contains_chart_question(b'{"messages": []}'))

    def test_chart_trace_evidence_requires_a_page_five_read(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            (data_dir / "conversations.json").write_text(json.dumps({
                "conv_a": {"turns": [{
                    "question": "Figure 4-1 DE bearing at hour 6",
                    "trace": [
                        {"action": "retrieve", "document_id": "doc_a"},
                        {"action": "page_read", "document_id": "doc_a", "page": 5},
                    ],
                }]}
            }))
            evidence = pdf._chart_trace_evidence(data_dir)
            self.assertTrue(evidence["page_5_read"])

    def test_model_tool_declarations_are_counted_separately_from_execution(self):
        response = json.dumps({"choices": [{"message": {"tool_calls": [
            {"id": "call_a"}, {"id": "call_b"},
        ]}}]}).encode()
        self.assertEqual(pdf._tool_call_declaration_count(response), 2)
        self.assertEqual(
            pdf._tool_call_declaration_count(b'{"choices":[{"message":{}}]}'), 0
        )
        self.assertIsNone(pdf._tool_call_declaration_count(b"", "text/plain"))
        self.assertIsNone(pdf._sum_tool_call_declarations([
            {"model_tool_call_declarations": 1},
            {"model_tool_call_declarations": None},
        ]))

    def test_streamed_tool_declarations_count_distinct_call_ids(self):
        response = (
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a"}]}}]}\n'
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"lookup"}}]}}]}\n'
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_b"}]}}]}\n'
            b'data: [DONE]\n'
        )
        self.assertEqual(
            pdf._tool_call_declaration_count(response, "text/event-stream"), 2
        )

    def test_proxy_calls_from_is_a_method_and_returns_calls_since_offset(self):
        proxy = object.__new__(pdf.GemmaProxy)
        proxy.calls = [{"id": 0}, {"id": 1}, {"id": 2}]
        proxy.lock = threading.Lock()
        self.assertEqual(proxy.calls_from(1), [{"id": 1}, {"id": 2}])

    def test_saved_trace_metrics_keep_question_scopes_separate(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            (data_dir / "conversations.json").write_text(json.dumps({
                "conv": {"turns": [
                    {"question": "Figure 4-1 DE bearing hour 6", "trace": [
                        {"action": "retrieve"}, {"action": "page_read"},
                    ]},
                    {"question": "serial number calibration", "trace": [
                        {"action": "retrieve"},
                    ]},
                ]}
            }))
            metrics = pdf._saved_trace_metrics(data_dir)
        self.assertEqual(metrics["all_saved_turns"], {"retrieve": 2, "page_read": 1})
        self.assertEqual(
            metrics["by_question"]["chart_question"],
            {"retrieve": 1, "page_read": 1},
        )
        self.assertEqual(
            metrics["by_question"]["unsupported_serial_question"],
            {"retrieve": 1},
        )

    def test_runnable_code_digest_covers_ui_and_launcher(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "source"
            source.mkdir()
            for name, content in (
                ("app.py", "print('app')"),
                ("index.html", "<main></main>"),
                ("run.sh", "exec python3 -m uvicorn"),
                ("runtime.json", "{}"),
            ):
                (source / name).write_text(content)
            original = pdf._runnable_code_sha256(source)
            (source / "index.html").write_text("<main>updated</main>")
            self.assertNotEqual(original, pdf._runnable_code_sha256(source))

    def test_browser_success_requires_a_zero_exit_for_the_current_run(self):
        report = {"status": "passed"}
        self.assertTrue(pdf._browser_result_passed(report, 0))
        self.assertFalse(pdf._browser_result_passed(report, 1))

    def test_rerun_clears_saved_browser_and_smoke_reports(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            stale_reports = [root / "browser.json", root / "smoke.json"]
            for path in stale_reports:
                path.write_text('{"status":"passed"}')
            pdf._clear_stale_outputs(stale_reports)
            self.assertTrue(all(not path.exists() for path in stale_reports))

    def test_readiness_failure_stops_only_the_owned_app_process(self):
        process = Mock()
        process.poll.return_value = None
        process.wait.return_value = 0
        log = StringIO()
        with patch.object(pdf, "_wait_ready", side_effect=TimeoutError("not ready")):
            with self.assertRaisesRegex(TimeoutError, "not ready"):
                pdf._wait_ready_owned("http://127.0.0.1:1", process, log, 1)
        process.terminate.assert_called_once_with()
        process.kill.assert_not_called()
        self.assertTrue(log.closed)

    def test_summary_preserves_missing_checks_as_failures(self):
        report = pdf._summarize(
            [{"check": "cover_fact", "passed": True, "evidence": {}}],
            ("cover_fact", "chart_fact"),
        )
        self.assertEqual(report["passed"], 1)
        self.assertEqual(report["total"], 2)
        self.assertEqual(report["failed"], ["chart_fact"])

    def test_baseline_does_not_mark_browser_as_passed(self):
        recorded = pdf.baseline()
        self.assertEqual(recorded["api_passed"], 15)
        self.assertEqual(recorded["api_total"], 18)
        self.assertEqual(recorded["workspace_passed"], 9)
        self.assertEqual(recorded["workspace_total"], 9)
        self.assertEqual(recorded["browser_status"], "unrun")

    def test_saved_results_find_check_by_id(self):
        report = {
            "api_checks": [{
                "check": "chart_fact",
                "passed": False,
                "evidence": {"reason": "not grounded"},
            }],
            "workspace_checks": [],
        }
        result = pdf.verify_check("chart_fact", report)
        self.assertFalse(result["passed"])
        with self.assertRaises(KeyError):
            pdf.verify_check("not-a-pdf-check", report)

    def test_fixtures_are_independent_pdf_documents(self):
        self.assertTrue(pdf.PILOT_PDF.is_file())
        self.assertTrue(pdf.HOLDOUT_PDF.is_file())
        pilot = pdf.PILOT_PDF.read_bytes()
        holdout = pdf.HOLDOUT_PDF.read_bytes()
        self.assertTrue(pilot.startswith(b"%PDF-"))
        self.assertTrue(holdout.startswith(b"%PDF-"))
        self.assertNotEqual(pilot, holdout)


if __name__ == "__main__":
    unittest.main()
