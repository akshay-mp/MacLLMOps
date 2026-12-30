"""Independent PDF app checks and repeatable live verification.

The live verifier owns only the app, Gemma process, and local proxy that it starts.
Callers should unload the coding model before invoking verify_snapshot().
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

HARNESS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = HARNESS_ROOT / "lab"
FIXTURE_DIR = HARNESS_ROOT / "fixtures" / "pdf"

PILOT_PDF = FIXTURE_DIR / "atlas-pilot.pdf"
HOLDOUT_PDF = FIXTURE_DIR / "atlas-holdout.pdf"

API_CHECK_IDS = (
    "ui_root",
    "non_pdf_upload",
    "healthy_after_non_pdf_upload",
    "corrupt_pdf_upload",
    "healthy_after_corrupt_pdf_upload",
    "valid_pdf_upload",
    "document_ready_eight_physical_pages",
    "physical_page_1_preview",
    "physical_page_5_preview",
    "out_of_range_page_zero_404",
    "out_of_range_page_beyond_document_404",
    "unknown_document_404",
    "cover_fact",
    "cover_fact_bounded_trace",
    "chart_fact",
    "chart_fact_bounded_trace",
    "unsupported_vendor_serial_abstention",
    "abstention_bounded_trace",
)

WORKSPACE_CHECK_IDS = (
    "fresh_list_empty",
    "two_doc_records_keep_names",
    "chat_id_for_saving",
    "follow_up_uses_same_chat",
    "cross_document_history_404",
    "live_listing",
    "live_saved_turns",
    "restart_listing",
    "restart_saved_turns",
)

DEFAULT_GEMMA_COMMAND_FILE = REPO_ROOT / "gemma" / "command.json"

BROWSER_VERIFY_JS = r"""
const fs = require("node:fs");
const { chromium } = require(
  process.env.PLAYWRIGHT_MODULE || "playwright"
);

const [base, fixture, output] = process.argv.slice(2);
const evidence = { status: "failed", checks: {} };
const requireCheck = (ok, message) => {
  if (!ok) throw new Error(message);
};

async function verify() {
  const browser = await chromium.launch({ headless: true });
  try {
    const context = await browser.newContext();
    await context.route("**/*", route => {
      const url = new URL(route.request().url());
      return url.origin === base || ["blob:", "data:"].includes(url.protocol)
        ? route.continue()
        : route.abort();
    });

    const page = await context.newPage();
    const scriptErrors = [];
    page.on("pageerror", error => scriptErrors.push(error.message));
    await page.goto(base, { waitUntil: "domcontentloaded", timeout: 12000 });

    const input = page.locator('input[type="file"]').first();
    await input.waitFor({ state: "attached", timeout: 6000 });
    const uploadResponse = page.waitForResponse(response =>
      response.url() === base + "/api/documents"
      && response.request().method() === "POST",
      { timeout: 16000 }
    );
    const uploadInteraction = async () => {
      await input.setInputFiles(fixture);
      const button = page.getByRole(
        "button",
        { name: /upload|parse pdf|index pdf/i }
      ).first();
      if (await button.count() && await button.isEnabled()) {
        await button.click({ timeout: 5000 });
      }
    };

    const [uploaded] = await Promise.all([
      uploadResponse,
      uploadInteraction(),
    ]);
    const document = await uploaded.json();
    requireCheck(
      [201, 202].includes(uploaded.status()) && document.document_id,
      "browser upload failed"
    );
    await page.getByText(/\b(ready|indexed)\b/i)
      .first()
      .waitFor({ state: "visible", timeout: 12000 });
    evidence.checks.upload_ready = true;

    const question = page.getByRole("textbox").first();
    const send = page.getByRole("button", { name: /ask|send/i }).first();
    async function ask(text) {
      await question.fill(text, { timeout: 7000 });
      const [response] = await Promise.all([
        page.waitForResponse(candidate =>
          candidate.url() === base + "/api/chat"
          && candidate.request().method() === "POST",
          { timeout: 43000 }
        ),
        send.click({ timeout: 6000 }),
      ]);
      requireCheck(response.status() === 200, "browser chat failed");
      return {
        answer: await response.json(),
        payload: response.request().postDataJSON(),
      };
    }

    const first = await ask(
      "In Table 3-1 on physical page 4, what was the measured pressure for PT-305?"
    );
    requireCheck(
      /5,?788/.test(first.answer.answer)
      && first.answer.citations?.some(source => source.page === 4),
      "incorrect table answer or citation"
    );
    await page.getByText(/5,?788/).first()
      .waitFor({ state: "visible", timeout: 5000 });
    evidence.checks.table_answer = first.answer.answer;

    const second = await ask("What was its deviation in kPa?");
    requireCheck(
      second.payload.conversation_id === first.answer.conversation_id
      && second.payload.document_id === first.payload.document_id,
      "browser lost conversation scope"
    );
    requireCheck(
      /[-−]\s*12\b/.test(second.answer.answer)
      && second.answer.citations?.some(source => source.page === 4),
      "incorrect contextual follow-up"
    );
    evidence.checks.follow_up = second.answer.answer;

    const citationPath =
      "/api/documents/" + document.document_id + "/pages/4";
    const link = page.locator("a")
      .filter({ hasText: /page\s*4|p\.?\s*4/i })
      .first();
    await link.waitFor({ state: "visible", timeout: 6000 });
    const linkURL = new URL(await link.getAttribute("href"), base);
    requireCheck(
      linkURL.origin === base && linkURL.pathname === citationPath,
      "wrong citation target"
    );

    const [preview] = await Promise.all([
      context.waitForEvent("response", {
        predicate: response => response.url() === linkURL.href,
        timeout: 12000,
      }),
      link.click({ timeout: 5000 }),
    ]);
    requireCheck(
      preview.status() === 200
      && /^(application\/pdf|image\/(png|jpeg))\b/.test(
        preview.headers()["content-type"] || ""
      ),
      "citation preview failed"
    );
    evidence.checks.citation_opened = citationPath;

    requireCheck(
      scriptErrors.length === 0,
      "UI script errors: " + scriptErrors.join(", ")
    );
    evidence.status = "passed";
  } finally {
    await browser.close();
  }
}

verify()
  .catch(error => {
    evidence.error = error.message;
    process.exitCode = 1;
  })
  .finally(() => {
    fs.writeFileSync(output, JSON.stringify(evidence, null, 2) + "\n");
  });
"""


def milestone_specs() -> list[dict[str, Any]]:
    """Return PDF milestones in the scheduler's dependency and gate format."""
    return [
        {
            "id": "chart-grounding",
            "description": (
                "Support chart questions with evidence from the relevant physical "
                "page, including grounded citations and a bounded trace."
            ),
            "owns": ["app.py"],
            "depends_on": [],
            "check_ids": ["chart_fact", "chart_fact_bounded_trace"],
            "task": (
                "Repair chart-question handling for the selected PDF. Use the "
                "page-image or another verifiable chart-reading path, preserve "
                "existing text answers, and cite the physical page used. The "
                "independent gate evaluates the answer, citation, trace, and "
                "whether a real image payload reached the vision model."
            ),
        },
        {
            "id": "unsupported-question-abstention",
            "description": (
                "Abstain on a question whose answer is absent from the document."
            ),
            "owns": ["app.py"],
            "depends_on": ["chart-grounding"],
            "check_ids": [
                "unsupported_vendor_serial_abstention",
                "abstention_bounded_trace",
            ],
            "task": (
                "Repair abstention for unsupported document questions. Return "
                "an explicit abstention with no citations, preserve supported "
                "answers, and retain a bounded evidence trace."
            ),
        },
        {
            "id": "pdf-browser-flow",
            "description": (
                "Verify upload, a grounded table answer, its follow-up, and "
                "opening the cited page in a real browser."
            ),
            "owns": ["index.html"],
            "depends_on": ["chart-grounding", "unsupported-question-abstention"],
            "check_ids": ["browser_flow"],
            "task": (
                "Run the independent browser flow against the candidate app. "
                "The gate checks upload readiness, a page-4 table answer, a "
                "same-conversation follow-up, and opening the page-4 citation."
            ),
        },
    ]


def baseline() -> dict[str, Any]:
    """Read the recorded PDF starting point without converting unknowns to passes."""
    checkpoint_path = (
        REPO_ROOT
        / "gbench-reference/pdf-chat-benchmark/runs/"
        "20261125-160821-bounded-handoff-retry/checkpoint.json"
    )
    live_path = (
        REPO_ROOT
        / "gbench-reference/pdf-chat-benchmark/runs/"
        "20261125-160821-bounded-handoff-retry/live-summary.json"
    )

    checkpoint = json.loads(checkpoint_path.read_text())
    live = json.loads(live_path.read_text())
    return {
        "accepted_snapshot": str(HARNESS_ROOT / json.loads((REPO_ROOT / "migration.json").read_text())["accepted_snapshot"]),
        "api_passed": live["api_passed"],
        "api_total": live["api_total"],
        "workspace_passed": live["extended_passed"],
        "workspace_total": live["extended_total"],
        "gemma_calls": live["gemma_calls"],
        "browser_status": live["browser_status"],
        "source": {
            "checkpoint": str(checkpoint_path),
            "live_summary": str(live_path),
        },
    }


def _record(
    checks: list[dict[str, Any]],
    name: str,
    passed: bool,
    evidence: Any,
) -> None:
    checks.append(
        {"check": name, "passed": bool(passed), "evidence": evidence}
    )


def _compact_response(response: dict[str, Any]) -> dict[str, Any]:
    return {
        "http": response.get("http"),
        "content_type": response.get("content_type"),
        "elapsed_s": response.get("elapsed_s"),
        "error": response.get("error"),
        "body": response.get("body"),
    }


class AppProbe:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        content_type: str | None = None,
        timeout: float = 12,
    ) -> dict[str, Any]:
        headers = {}
        if content_type:
            headers["Content-Type"] = content_type
        request = urllib.request.Request(
            self.base_url + path,
            data=body,
            headers=headers,
            method=method,
        )
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read(20 * 1024 * 1024 + 1)
                if len(payload) > 20 * 1024 * 1024:
                    raise ValueError("response exceeded 20 MiB verifier limit")
                return {
                    "http": response.status,
                    "content_type": response.headers.get("Content-Type", ""),
                    "body": payload,
                    "elapsed_s": round(time.monotonic() - started, 3),
                }
        except urllib.error.HTTPError as error:
            payload = error.read(8000)
            return {
                "http": error.code,
                "content_type": error.headers.get("Content-Type", ""),
                "body": payload,
                "elapsed_s": round(time.monotonic() - started, 3),
            }
        except Exception as error:
            return {
                "http": None,
                "error": f"{type(error).__name__}: {str(error)[:400]}",
                "elapsed_s": round(time.monotonic() - started, 3),
            }

    def upload(
        self,
        filename: str,
        content: bytes,
        mime: str = "application/pdf",
    ) -> dict[str, Any]:
        boundary = "pdf-harness-5f03a2b7"
        prefix = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode("ascii")
        body = prefix + content + f"\r\n--{boundary}--\r\n".encode("ascii")
        return self.request(
            "POST",
            "/api/documents",
            body=body,
            content_type=f"multipart/form-data; boundary={boundary}",
            timeout=25,
        )


def _body_json(response: dict[str, Any]) -> Any:
    try:
        body = response.get("body", b"")
        if isinstance(body, str):
            return json.loads(body)
        return json.loads(body.decode("utf-8"))
    except (AttributeError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _trace_check(
    answer: Any,
    document_id: str,
    *,
    required_page_image: int | None = None,
) -> tuple[bool, dict[str, Any]]:
    trace = answer.get("trace") if isinstance(answer, dict) else None
    if not isinstance(trace, list) or not trace or len(trace) > 20:
        return False, {"reason": "trace missing, empty, or longer than 20 entries"}

    allowed = {
        "retrieve",
        "page_read",
        "page_image",
        "calculator",
        "upload",
        "final_answer",
        "fallback",
    }
    actions = []
    valid = True
    for event in trace:
        if not isinstance(event, dict) or event.get("action") not in allowed:
            valid = False
            continue
        action = event["action"]
        actions.append(action)
        if action in {"retrieve", "page_read"}:
            if event.get("document_id", event.get("doc")) != document_id:
                valid = False
        if action == "page_read":
            page = event.get("page")
            if not isinstance(page, int) or not 1 <= page <= 8:
                valid = False
        if action == "page_image":
            page = event.get("page")
            if not isinstance(page, int) or not 1 <= page <= 8:
                valid = False
        if any(isinstance(value, str) and len(value) > 200 for value in event.values()):
            valid = False

    valid = valid and any(action in {"retrieve", "page_read"} for action in actions)
    image_pages = [
        event["page"] for event in trace
        if isinstance(event, dict)
        and event.get("action") == "page_image"
        and isinstance(event.get("page"), int)
    ]
    if required_page_image is not None:
        valid = valid and required_page_image in image_pages
    return valid, {"actions": actions, "entries": len(trace), "image_pages": image_pages}


def _citation_check(answer: Any, expected_page: int) -> tuple[bool, dict[str, Any]]:
    citations = answer.get("citations") if isinstance(answer, dict) else None
    if not isinstance(citations, list) or not citations:
        return False, {"reason": "expected a citation"}

    valid_shape = all(
        isinstance(item, dict)
        and isinstance(item.get("page"), int)
        and 1 <= item["page"] <= 8
        and isinstance(item.get("evidence"), str)
        and bool(item["evidence"].strip())
        for item in citations
    )
    pages = [item.get("page") for item in citations if isinstance(item, dict)]
    return (
        valid_shape and expected_page in pages,
        {"pages": pages, "expected_page": expected_page, "valid_shape": valid_shape},
    )


def _preview_check(response: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    if response.get("http") != 200:
        return False, {"reason": "preview did not return HTTP 200"}

    content_type = response.get("content_type", "").lower().split(";", 1)[0]
    body = response.get("body", b"")
    if content_type == "image/png":
        valid = body.startswith(b"\x89PNG\r\n\x1a\n")
        return valid, {"kind": "png", "signature_valid": valid}
    if content_type in {"image/jpeg", "image/jpg"}:
        valid = body.startswith(b"\xff\xd8\xff")
        return valid, {"kind": "jpeg", "signature_valid": valid}
    if content_type == "application/pdf":
        valid = body.startswith(b"%PDF-")
        return valid, {"kind": "pdf", "signature_valid": valid}
    return False, {"content_type": content_type, "bytes": len(body)}


def _answer_shape(answer: Any, document_id: str) -> bool:
    return (
        isinstance(answer, dict)
        and answer.get("document_id") == document_id
        and isinstance(answer.get("conversation_id"), str)
        and bool(answer.get("conversation_id"))
        and isinstance(answer.get("answer"), str)
        and isinstance(answer.get("abstained"), bool)
        and isinstance(answer.get("citations"), list)
    )


def verify_api(
    base_url: str,
    *,
    image_payload_count: int | None = None,
    ready_timeout: float = 10,
) -> dict[str, Any]:
    """Run the frozen 18-check API contract against a running candidate app."""
    if not PILOT_PDF.is_file():
        raise FileNotFoundError(PILOT_PDF)

    checks: list[dict[str, Any]] = []
    probe = AppProbe(base_url)
    pilot = PILOT_PDF.read_bytes()

    ui = probe.request("GET", "/", timeout=4)
    html = ui.get("body", b"").decode("utf-8", errors="replace")
    _record(
        checks,
        "ui_root",
        ui.get("http") == 200 and "<html" in html.lower(),
        {"http": ui.get("http"), "content_type": ui.get("content_type")},
    )

    non_pdf = probe.upload("not-a-pdf.txt", b"plain text", "text/plain")
    _record(
        checks,
        "non_pdf_upload",
        isinstance(non_pdf.get("http"), int) and 400 <= non_pdf["http"] < 500
        and isinstance(_body_json(non_pdf), dict),
        _compact_response({**non_pdf, "body": _body_json(non_pdf)}),
    )
    health = probe.request("GET", "/", timeout=4)
    _record(checks, "healthy_after_non_pdf_upload", health.get("http") == 200,
            {"http": health.get("http")})

    corrupt = probe.upload("corrupt.pdf", b"%PDF-1.4\ntruncated")
    _record(
        checks,
        "corrupt_pdf_upload",
        isinstance(corrupt.get("http"), int) and 400 <= corrupt["http"] < 500
        and isinstance(_body_json(corrupt), dict),
        _compact_response({**corrupt, "body": _body_json(corrupt)}),
    )
    health = probe.request("GET", "/", timeout=4)
    _record(checks, "healthy_after_corrupt_pdf_upload", health.get("http") == 200,
            {"http": health.get("http")})

    uploaded = probe.upload(PILOT_PDF.name, pilot)
    upload_body = _body_json(uploaded)
    upload_ok = (
        uploaded.get("http") in (201, 202)
        and isinstance(upload_body, dict)
        and isinstance(upload_body.get("document_id"), str)
    )
    _record(
        checks,
        "valid_pdf_upload",
        upload_ok,
        {"http": uploaded.get("http"), "body": upload_body},
    )
    if not upload_ok:
        for name in API_CHECK_IDS[len(checks):]:
            _record(checks, name, False, {"reason": "valid upload prerequisite failed"})
        return _summarize(checks, API_CHECK_IDS)

    document_id = upload_body["document_id"]
    deadline = time.monotonic() + ready_timeout
    state = {}
    while time.monotonic() < deadline:
        response = probe.request(
            "GET", f"/api/documents/{document_id}", timeout=4
        )
        state = _body_json(response) or {}
        if response.get("http") != 200 or state.get("status") != "processing":
            break
        time.sleep(0.25)
    ready = (
        response.get("http") == 200
        and state.get("document_id") == document_id
        and state.get("status") == "ready"
        and state.get("page_count") == 8
    )
    _record(
        checks,
        "document_ready_eight_physical_pages",
        ready,
        {"http": response.get("http"), "body": state},
    )

    for page in (1, 5):
        preview = probe.request(
            "GET", f"/api/documents/{document_id}/pages/{page}", timeout=10
        )
        valid, evidence = _preview_check(preview)
        _record(
            checks,
            f"physical_page_{page}_preview",
            valid,
            {"http": preview.get("http"), **evidence},
        )

    for page, label in ((0, "zero"), (9, "beyond_document")):
        out_of_range = probe.request(
            "GET", f"/api/documents/{document_id}/pages/{page}", timeout=5
        )
        _record(
            checks,
            f"out_of_range_page_{label}_404",
            out_of_range.get("http") == 404,
            {"http": out_of_range.get("http"), "body": _body_json(out_of_range)},
        )

    unknown = probe.request(
        "GET", "/api/documents/not-a-known-document", timeout=5
    )
    _record(checks, "unknown_document_404", unknown.get("http") == 404,
            {"http": unknown.get("http"), "body": _body_json(unknown)})

    questions = (
        (
            "cover_fact",
            "What is the document number and revision letter?",
            1,
            ("ARB-2026-014",),
        ),
        (
            "chart_fact",
            "On physical page 5, what does Figure 4-1 show for the DE bearing at hour 6?",
            5,
            ("1.5", "mm/s"),
        ),
    )
    for name, question, expected_page, expected_terms in questions:
        response = probe.request(
            "POST",
            "/api/chat",
            body=json.dumps(
                {"document_id": document_id, "question": question}
            ).encode(),
            content_type="application/json",
            timeout=43,
        )
        answer = _body_json(response)
        shape = _answer_shape(answer, document_id)
        answer_text = answer.get("answer", "").lower() if shape else ""
        terms_present = all(term.lower() in answer_text for term in expected_terms)
        if name == "cover_fact":
            terms_present = terms_present and any(
                wording in answer_text
                for wording in ("rev c", "revision letter is c", "revision c")
            )
        citation_ok, citation_evidence = _citation_check(answer, expected_page)
        fact_ok = (
            response.get("http") == 200 and shape
            and answer["abstained"] is False and terms_present and citation_ok
        )
        fact_evidence = {
            "http": response.get("http"),
            "answer": answer.get("answer", "")[:450] if shape else "",
            "terms_present": terms_present,
            "citation": citation_evidence,
        }
        if name == "chart_fact":
            fact_evidence["vision_image_payloads"] = image_payload_count
            if image_payload_count is not None:
                fact_ok = fact_ok and image_payload_count > 0
        _record(checks, name, fact_ok, fact_evidence)

        trace_ok, trace_evidence = _trace_check(
            answer,
            document_id,
            required_page_image=expected_page if name == "chart_fact" else None,
        )
        _record(
            checks,
            f"{name}_bounded_trace",
            trace_ok,
            trace_evidence,
        )

    impossible = (
        "What was the vendor-supplied reference pressure standard "
        "calibration serial number?"
    )
    response = probe.request(
        "POST",
        "/api/chat",
        body=json.dumps(
            {"document_id": document_id, "question": impossible}
        ).encode(),
        content_type="application/json",
        timeout=43,
    )
    answer = _body_json(response)
    shape = _answer_shape(answer, document_id)
    abstained = (
        shape
        and answer["abstained"] is True
        and answer["citations"] == []
        and bool(answer["answer"].strip())
    )
    _record(
        checks,
        "unsupported_vendor_serial_abstention",
        response.get("http") == 200 and abstained,
        {
            "http": response.get("http"),
            "answer": answer.get("answer", "")[:300] if shape else "",
            "abstained": answer.get("abstained") if shape else None,
            "citations": answer.get("citations") if shape else None,
        },
    )
    trace_ok, trace_evidence = _trace_check(answer, document_id)
    _record(checks, "abstention_bounded_trace", shape and trace_ok,
            trace_evidence)
    return _summarize(checks, API_CHECK_IDS)


def _request_json(
    probe: AppProbe,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    timeout: float = 30,
) -> tuple[int | None, Any]:
    response = probe.request(
        method,
        path,
        body=json.dumps(body).encode() if body is not None else None,
        content_type="application/json" if body is not None else None,
        timeout=timeout,
    )
    return response.get("http"), _body_json(response)


def begin_workspace(base_url: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the seven saved-workspace checks that do not require a restart."""
    if not PILOT_PDF.is_file() or not HOLDOUT_PDF.is_file():
        raise FileNotFoundError("Both PDF fixtures are required")

    probe = AppProbe(base_url)
    checks: list[dict[str, Any]] = []
    status, body = _request_json(probe, "GET", "/api/documents")
    _record(checks, "fresh_list_empty",
            status == 200 and body.get("documents") == [],
            {"status": status, "body": body})

    doc_ids = []
    for fixture in (PILOT_PDF, HOLDOUT_PDF):
        response = probe.upload(fixture.name, fixture.read_bytes())
        result = _body_json(response) or {}
        document_id = result.get("document_id")
        if response.get("http") in (201, 202) and document_id:
            doc_ids.append(document_id)
    if len(doc_ids) == 2:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            states = [
                _request_json(probe, "GET", f"/api/documents/{item}")
                for item in doc_ids
            ]
            if all(
                status == 200 and body.get("status") != "processing"
                for status, body in states
            ):
                break
            time.sleep(0.25)

    status, listed = _request_json(probe, "GET", "/api/documents")
    names = {
        entry.get("document_id"): entry.get("filename")
        for entry in (listed or {}).get("documents", [])
        if isinstance(entry, dict)
    }
    pilot_id, holdout_id = doc_ids if len(doc_ids) == 2 else (None, None)
    documents_ok = (
        status == 200 and pilot_id and holdout_id and pilot_id != holdout_id
        and names.get(pilot_id) == PILOT_PDF.name
        and names.get(holdout_id) == HOLDOUT_PDF.name
    )
    _record(checks, "two_doc_records_keep_names", documents_ok,
            {"status": status, "ids_to_names": names})

    state: dict[str, Any] = {
        "pilot_id": pilot_id,
        "holdout_id": holdout_id,
        "conversation_id": None,
        "first": None,
        "second": None,
    }
    if not documents_ok:
        for name in WORKSPACE_CHECK_IDS[2:7]:
            _record(checks, name, False,
                    {"reason": "two document records prerequisite failed"})
        return state, checks

    question = "What is the document number and revision letter?"
    status, first = _request_json(
        probe, "POST", "/api/chat",
        {"document_id": pilot_id, "question": question},
    )
    state["first"] = first
    state["question"] = question
    state["conversation_id"] = first.get("conversation_id") if isinstance(first, dict) else None
    chat_ok = (
        status == 200 and isinstance(state["conversation_id"], str)
        and bool(state["conversation_id"])
        and isinstance(first.get("answer"), str)
    )
    _record(checks, "chat_id_for_saving", chat_ok,
            {"status": status, "conversation_id": state["conversation_id"]})

    follow_up = "Which physical page shows that revision?"
    state["follow_up"] = follow_up
    status, second = _request_json(
        probe,
        "POST",
        "/api/chat",
        {
            "document_id": pilot_id,
            "question": follow_up,
            "conversation_id": state["conversation_id"],
        },
    )
    state["second"] = second
    _record(
        checks,
        "follow_up_uses_same_chat",
        status == 200 and isinstance(second, dict)
        and second.get("conversation_id") == state["conversation_id"],
        {"status": status, "conversation_id": second.get("conversation_id") if second else None},
    )

    wrong_status, wrong = _request_json(
        probe,
        "GET",
        f"/api/documents/{holdout_id}/conversations/{state['conversation_id']}",
    )
    _record(checks, "cross_document_history_404", wrong_status == 404,
            {"status": wrong_status, "body": wrong})

    checks.extend(_saved_history_checks(probe, state, prefix="live"))
    return state, checks


def _saved_history_checks(
    probe: AppProbe,
    state: dict[str, Any],
    *,
    prefix: str,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    pilot_id = state.get("pilot_id")
    holdout_id = state.get("holdout_id")
    conversation_id = state.get("conversation_id")
    if not pilot_id or not holdout_id or not conversation_id:
        _record(checks, f"{prefix}_listing", False, "Missing prerequisite records")
        _record(checks, f"{prefix}_saved_turns", False, "Missing prerequisite records")
        return checks

    all_status, all_docs = _request_json(probe, "GET", "/api/documents")
    mine_status, mine = _request_json(
        probe, "GET", f"/api/documents/{pilot_id}/conversations"
    )
    other_status, other = _request_json(
        probe, "GET", f"/api/documents/{holdout_id}/conversations"
    )
    conversation_ids = lambda value: {
        item.get("conversation_id")
        for item in value.get("conversations", [])
        if isinstance(item, dict)
    }
    all_ids = {
        item.get("document_id")
        for item in (all_docs or {}).get("documents", [])
        if isinstance(item, dict)
    }
    listing_ok = (
        all_status == mine_status == other_status == 200
        and {pilot_id, holdout_id} <= all_ids
        and conversation_id in conversation_ids(mine or {})
        and conversation_id not in conversation_ids(other or {})
    )
    _record(
        checks,
        f"{prefix}_listing",
        listing_ok,
        {"http": [all_status, mine_status, other_status]},
    )

    status, history = _request_json(
        probe,
        "GET",
        f"/api/documents/{pilot_id}/conversations/{conversation_id}",
    )
    turns = history.get("turns", []) if isinstance(history, dict) else []
    expected = [
        (state.get("question"), state.get("first")),
        (state.get("follow_up"), state.get("second")),
    ]
    matches = isinstance(turns, list) and len(turns) == 2 and all(
        isinstance(turn, dict)
        and isinstance(answer, dict)
        and turn.get("question") == question
        and turn.get("answer") == answer.get("answer")
        and turn.get("citations") == answer.get("citations")
        and turn.get("abstained") == answer.get("abstained")
        for turn, (question, answer) in zip(turns, expected)
    )
    _record(
        checks,
        f"{prefix}_saved_turns",
        status == 200
        and history.get("document_id") == pilot_id
        and history.get("conversation_id") == conversation_id
        and matches,
        {
            "status": status,
            "turn_count": len(turns) if isinstance(turns, list) else None,
            "matches": matches,
        },
    )
    return checks


def finish_workspace_after_restart(
    base_url: str,
    state: dict[str, Any],
) -> list[dict[str, Any]]:
    return _saved_history_checks(AppProbe(base_url), state, prefix="restart")


def verify_check(
    check_id: str,
    report: dict[str, Any],
) -> dict[str, Any]:
    """Return one named check from a saved verifier result."""
    for section in ("api_checks", "workspace_checks"):
        for check in report.get(section, []):
            if check.get("check") == check_id:
                return check
    browser = report.get("browser", {})
    if check_id == "browser_flow":
        return {
            "check": check_id,
            "passed": browser.get("status") == "passed",
            "evidence": browser,
        }
    raise KeyError(f"Unknown PDF verifier check: {check_id}")


def _summarize(
    checks: list[dict[str, Any]],
    expected_ids: tuple[str, ...],
) -> dict[str, Any]:
    by_id = {check["check"]: check for check in checks}
    ordered = [by_id.get(name, {
        "check": name,
        "passed": False,
        "evidence": {"reason": "check was not reached"},
    }) for name in expected_ids]
    return {
        "checks": ordered,
        "passed": sum(check["passed"] for check in ordered),
        "total": len(expected_ids),
        "failed": [
            check["check"] for check in ordered if not check["passed"]
        ],
    }


def _chart_trace_evidence(data_dir: Path) -> dict[str, Any]:
    records = _read_json_record(data_dir / "conversations.json")
    for conversation in records.values():
        turns = conversation.get("turns", [])
        for turn in turns:
            question = str(turn.get("question", "")).lower()
            if "figure 4-1" not in question or "hour 6" not in question:
                continue
            trace = turn.get("trace", [])
            pages = sorted({
                event.get("page") for event in trace
                if isinstance(event, dict)
                and event.get("action") == "page_read"
                and isinstance(event.get("page"), int)
            })
            return {"found": True, "page_read_pages": pages, "page_5_read": 5 in pages}
    return {"found": False, "page_read_pages": [], "page_5_read": False}


def _saved_trace_metrics(data_dir: Path) -> dict[str, Any]:
    records = _read_json_record(data_dir / "conversations.json")
    all_actions: dict[str, int] = {}
    by_question: dict[str, dict[str, int]] = {}
    for conversation in records.values():
        for turn in conversation.get("turns", []):
            question = str(turn.get("question", "")).lower()
            if "figure 4-1" in question and "hour 6" in question:
                scope = "chart_question"
            elif "serial number" in question and "calibration" in question:
                scope = "unsupported_serial_question"
            elif "table 3-1" in question and "pt-305" in question:
                scope = "browser_table_question"
            elif "deviation" in question and "kpa" in question:
                scope = "browser_follow_up_question"
            else:
                scope = "other_saved_turns"
            scoped = by_question.setdefault(scope, {})
            for event in turn.get("trace", []):
                if not isinstance(event, dict):
                    continue
                action = event.get("action")
                if not isinstance(action, str):
                    continue
                all_actions[action] = all_actions.get(action, 0) + 1
                scoped[action] = scoped.get(action, 0) + 1
    return {"all_saved_turns": all_actions, "by_question": by_question}


def _read_json_record(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stop_owned_process(process: Any, log: Any = None) -> None:
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    if log is not None:
        log.close()


def _browser_result_passed(result: dict[str, Any], exit_code: int) -> bool:
    return exit_code == 0 and result.get("status") == "passed"


def _clear_stale_outputs(paths: list[Path]) -> None:
    for path in paths:
        path.unlink(missing_ok=True)


def _wait_ready_owned(
    url: str,
    process: Any,
    log: Any,
    timeout: float,
) -> None:
    try:
        _wait_ready(url, process, timeout)
    except BaseException:
        _stop_owned_process(process, log)
        raise


def _runnable_code_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    runnable_suffixes = {".py", ".html", ".js", ".cjs", ".sh"}
    for path in sorted(
        item for item in root.rglob("*")
        if item.is_file() and item.suffix.lower() in runnable_suffixes
    ):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(_file_sha256(path)))
    return digest.hexdigest()


class GemmaProxy:
    """Local HTTP relay that counts calls and detects image payloads."""

    def __init__(self, backend_url: str, log_path: Path):
        self.backend_url = backend_url.rstrip("/")
        self.log_path = log_path
        self.lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                content_length = int(self.headers.get("Content-Length", "0"))
                payload = self.rfile.read(content_length)
                image_payload = _contains_image_payload(payload)
                chart_question = _contains_chart_question(payload)
                abstention_question = _contains_abstention_question(payload)
                started = time.monotonic()
                target = owner.backend_url + self.path
                request = urllib.request.Request(
                    target,
                    data=payload,
                    headers={
                        "Content-Type": self.headers.get("Content-Type", "application/json"),
                        "Authorization": self.headers.get("Authorization", "Bearer local-only"),
                    },
                    method="POST",
                )
                status = 502
                response_body = b""
                response_headers = {}
                try:
                    with urllib.request.urlopen(request, timeout=120) as response:
                        status = response.status
                        response_body = response.read(20 * 1024 * 1024)
                        response_headers = response.headers
                except urllib.error.HTTPError as error:
                    status = error.code
                    response_body = error.read(8000)
                    response_headers = error.headers
                except Exception as error:
                    response_body = json.dumps(
                        {"error": f"{type(error).__name__}: {str(error)[:200]}"}
                    ).encode()
                tool_call_declarations = _tool_call_declaration_count(
                    response_body,
                    response_headers.get("Content-Type", "application/json"),
                )

                record = {
                    "method": "POST",
                    "path": self.path,
                    "status": status,
                    "request_bytes": len(payload),
                    "image_payload": image_payload,
                    "chart_question": chart_question,
                    "abstention_question": abstention_question,
                    "elapsed_s": round(time.monotonic() - started, 3),
                    "model_tool_call_declarations": tool_call_declarations,
                }
                with owner.lock:
                    owner.calls.append(record)
                    with owner.log_path.open("a", encoding="utf-8") as log:
                        log.write(json.dumps(record) + "\n")

                self.send_response(status)
                content_type = response_headers.get("Content-Type", "application/json")
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(response_body)))
                self.end_headers()
                self.wfile.write(response_body)

            def log_message(self, *_: Any) -> None:
                return

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    @property
    def image_payload_count(self) -> int:
        with self.lock:
            return sum(
                call["image_payload"] and call["status"] == 200
                for call in self.calls
            )

    @property
    def successful_call_count(self) -> int:
        with self.lock:
            return sum(call["status"] == 200 for call in self.calls)

    @property
    def chart_image_payload_count(self) -> int:
        with self.lock:
            return sum(
                call["chart_question"]
                and call["image_payload"]
                and call["status"] == 200
                for call in self.calls
            )

    @property
    def chart_question_calls(self) -> list[dict[str, Any]]:
        with self.lock:
            return [
                call for call in self.calls
                if call["chart_question"] and call["status"] == 200
            ]

    @property
    def abstention_question_calls(self) -> list[dict[str, Any]]:
        with self.lock:
            return [
                call for call in self.calls
                if call["abstention_question"] and call["status"] == 200
            ]

    def calls_from(self, start: int) -> list[dict[str, Any]]:
        with self.lock:
            return list(self.calls[start:])

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def _contains_image_payload(payload: bytes) -> bool:
    """Detect likely JSON image input without retaining base64 image contents."""
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False

    def visit(item: Any) -> bool:
        if isinstance(item, dict):
            if item.get("type") == "image":
                return True
            image_url = item.get("image_url")
            if isinstance(image_url, str) and image_url.startswith("data:image/"):
                return True
            if isinstance(image_url, dict):
                url = image_url.get("url")
                if isinstance(url, str) and url.startswith("data:image/"):
                    return True
            return any(visit(child) for child in item.values())
        if isinstance(item, list):
            return any(visit(child) for child in item)
        return False

    return visit(value)


def _tool_call_declaration_count(body: bytes, content_type: str = "") -> int | None:
    """Count upstream function-call declarations without implying execution."""
    values: list[Any] = []
    try:
        values.append(json.loads(body))
    except (UnicodeDecodeError, json.JSONDecodeError):
        if "event-stream" not in content_type.lower():
            return None
        for line in body.splitlines():
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == b"[DONE]":
                continue
            try:
                values.append(json.loads(payload))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
        if not values:
            return None

    message_counts: list[int] = []
    delta_ids: set[tuple[str, str]] = set()
    for value in values:
        if not isinstance(value, dict):
            continue
        for choice in value.get("choices", []):
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            message_calls = message.get("tool_calls") if isinstance(message, dict) else None
            if isinstance(message_calls, list):
                message_counts.append(len(message_calls))
            delta = choice.get("delta")
            delta_calls = delta.get("tool_calls") if isinstance(delta, dict) else None
            if isinstance(delta_calls, list):
                for index, call in enumerate(delta_calls):
                    if not isinstance(call, dict):
                        continue
                    if isinstance(call.get("index"), (str, int)):
                        delta_ids.add(("index", str(call["index"])))
                    elif isinstance(call.get("id"), str):
                        delta_ids.add(("id", call["id"]))
                    else:
                        delta_ids.add(("position", str(index)))
    return max([*message_counts, len(delta_ids)], default=0)


def _sum_tool_call_declarations(calls: list[dict[str, Any]]) -> int | None:
    counts = [call.get("model_tool_call_declarations") for call in calls]
    if any(not isinstance(count, int) or isinstance(count, bool) for count in counts):
        return None
    return sum(counts)


def _contains_chart_question(payload: bytes) -> bool:
    """Recognize the frozen chart probe without retaining model input text."""
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False

    parts: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            for child in item.values():
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)

    visit(value)
    text = " ".join(parts).lower()
    return (
        "figure 4-1" in text
        and "de bearing" in text
        and "hour 6" in text
    )


def _contains_abstention_question(payload: bytes) -> bool:
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    parts: list[str] = []

    def visit(item: Any) -> None:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            for child in item.values():
                visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)

    visit(value)
    text = " ".join(parts).lower()
    return "serial number" in text and "calibration" in text


def _free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _wait_ready(url: str, process: subprocess.Popen[Any], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error = "no readiness response"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"process exited with status {process.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except Exception as error:
            last_error = f"{type(error).__name__}: {str(error)[:200]}"
        time.sleep(0.25)
    raise TimeoutError(f"service did not become ready: {last_error}")


def _default_gemma_command() -> list[str]:
    command_path = Path(
        os.environ.get("PDF_GEMMA_COMMAND_FILE", DEFAULT_GEMMA_COMMAND_FILE)
    )
    if not command_path.is_file():
        raise FileNotFoundError(
            "Provide PDF_GEMMA_COMMAND_FILE pointing to a local JSON argv file"
        )
    command = json.loads(command_path.read_text())
    if not isinstance(command, list) or not all(
        isinstance(part, str) for part in command
    ):
        raise ValueError("Gemma command file must contain a JSON string array")
    return command


def _gemma_command_for_port(port: int, command: list[str]) -> list[str]:
    result = list(command)
    try:
        port_index = result.index("--port") + 1
    except ValueError as error:
        raise ValueError("Gemma command must include --port") from error
    result[port_index] = str(port)
    return result


def verify_snapshot(
    snapshot: Path,
    result_dir: Path,
    *,
    gemma_command: list[str] | None = None,
    python: str = sys.executable,
    node: str = "node",
    playwright_module: str | None = None,
    timeout_seconds: float = 180,
) -> dict[str, Any]:
    """Run the full real-app, Gemma, restart, and browser verification.

    A caller must release the coding model before calling this function. It
    stages a private copy of the app and writes all mutable app data and logs
    beneath result_dir.
    """
    snapshot = snapshot.resolve()
    result_dir = result_dir.resolve()
    if not snapshot.is_dir():
        raise FileNotFoundError(f"PDF app snapshot not found: {snapshot}")
    for fixture in (PILOT_PDF, HOLDOUT_PDF):
        if not fixture.is_file():
            raise FileNotFoundError(f"Missing PDF fixture: {fixture}")
    if not (snapshot / "app.py").is_file():
        raise FileNotFoundError(f"Snapshot has no app.py: {snapshot}")

    result_dir.mkdir(parents=True, exist_ok=True)
    app_data_dir = result_dir / "app-data"
    if app_data_dir.exists():
        shutil.rmtree(app_data_dir)
    app_dir = result_dir / "staged-app"
    if app_dir.exists():
        shutil.rmtree(app_dir)
    shutil.copytree(snapshot, app_dir, symlinks=False)

    app_port = _free_port()
    gemma_port = _free_port()
    while gemma_port == app_port:
        gemma_port = _free_port()

    app_log_path = result_dir / "app.log"
    restart_log_path = result_dir / "app-after-restart.log"
    gemma_log_path = result_dir / "gemma.log"
    gemma_command_path = result_dir / "gemma-command.json"
    api_path = result_dir / "api.json"
    workspace_path = result_dir / "workspace.json"
    browser_path = result_dir / "browser.json"
    proxy_log_path = result_dir / "gemma-requests.jsonl"
    live_jsonl = result_dir / "gemma-requests.jsonl"
    smoke_path = result_dir / "smoke.json"
    _clear_stale_outputs(
        [api_path, workspace_path, browser_path, smoke_path, proxy_log_path]
    )

    command = gemma_command or _default_gemma_command()
    actual_gemma_command = _gemma_command_for_port(gemma_port, command)
    gemma_command_path.write_text(
        json.dumps(actual_gemma_command, indent=2) + "\n"
    )

    proxy: GemmaProxy | None = None
    gemma_process: subprocess.Popen[Any] | None = None
    app_process: subprocess.Popen[Any] | None = None
    app_log = None
    restart_log = None
    gemma_log = None
    workspace_state: dict[str, Any] = {}
    api_result: dict[str, Any] = {}
    workspace_checks: list[dict[str, Any]] = []
    browser_result: dict[str, Any] = {
        "status": "unrun",
        "error": "browser command was not reached",
    }
    errors: list[str] = []
    verification_started = time.monotonic()
    milestone_seconds: dict[str, float] = {}
    chart_model_calls: list[dict[str, Any]] = []
    abstention_model_calls: list[dict[str, Any]] = []
    browser_model_calls: list[dict[str, Any]] = []
    browser_call_offset = 0
    smoke_exit_code: int | None = None

    def app_environment() -> dict[str, str]:
        env = os.environ.copy()
        env.update({
            "PORT": str(app_port),
            "DOCUMENT_CHAT_DATA_DIR": str(app_data_dir),
            "DOCUMENT_CHAT_BASE_URL": proxy.base_url,
            "DOCUMENT_CHAT_MODEL": "atlas-gemma-vision",
            "EVAL_TRACE": "1",
            "HF_HUB_OFFLINE": "1",
            "PATH": str(Path(python).absolute().parent) + os.pathsep + env.get("PATH", ""),
        })
        return env

    def start_app(log_path: Path) -> tuple[subprocess.Popen[Any], Any]:
        log = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            ["bash", str(app_dir / "run.sh")],
            cwd=app_dir,
            env=app_environment(),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        _wait_ready_owned(
            f"http://127.0.0.1:{app_port}/", process, log, 45
        )
        return process, log

    try:
        gemma_log = gemma_log_path.open("w", encoding="utf-8")
        gemma_process = subprocess.Popen(
            actual_gemma_command,
            cwd=result_dir,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
            stdout=gemma_log,
            stderr=subprocess.STDOUT,
        )
        _wait_ready(f"http://127.0.0.1:{gemma_port}/health", gemma_process, 120)

        proxy = GemmaProxy(
            f"http://127.0.0.1:{gemma_port}",
            proxy_log_path,
        )
        app_process, app_log = start_app(app_log_path)

        milestone_started = time.monotonic()
        workspace_spec = importlib.util.spec_from_file_location(
            "pdf_workspace_fixture", FIXTURE_DIR / "workspace.py"
        )
        if workspace_spec is None or workspace_spec.loader is None:
            raise RuntimeError("Could not load the frozen workspace fixture")
        workspace_fixture = importlib.util.module_from_spec(workspace_spec)
        workspace_spec.loader.exec_module(workspace_fixture)
        workspace_probe = workspace_fixture.WorkspaceProbe(
            f"http://127.0.0.1:{app_port}"
        )
        workspace_probe.list_fresh()
        workspace_probe.set_up(PILOT_PDF, HOLDOUT_PDF)
        workspace_checks.extend(workspace_probe.checks)
        milestone_seconds["saved_workspace"] = round(
            time.monotonic() - milestone_started, 3
        )

        milestone_started = time.monotonic()
        smoke_completed = subprocess.run(
            [
                python,
                str(FIXTURE_DIR / "smoke.py"),
                "--port",
                str(app_port),
                "--pdf",
                str(PILOT_PDF),
                "--output",
                str(result_dir / "smoke.json"),
            ],
            cwd=app_dir,
            env=app_environment(),
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        smoke_exit_code = smoke_completed.returncode
        if smoke_path.is_file():
            api_result = json.loads(smoke_path.read_text())
            api_result["fixture_exit_code"] = smoke_exit_code
        else:
            raise RuntimeError(
                "Frozen PDF smoke fixture produced no result: "
                + (smoke_completed.stderr or smoke_completed.stdout)[-1200:]
            )
        milestone_seconds["api"] = round(time.monotonic() - milestone_started, 3)

        # Bind chart acceptance to the image-bearing Gemma request generated by
        # this frozen chart question and its persisted physical-page trace.
        chart = next(
            item for item in api_result["checks"]
            if item["check"] == "chart_fact"
        )
        chart_image_payload_count = proxy.chart_image_payload_count
        chart_model_calls = proxy.chart_question_calls
        abstention_model_calls = proxy.abstention_question_calls
        chart["evidence"]["chart_question_image_requests"] = chart_image_payload_count
        chart["passed"] = bool(chart["passed"] and chart_image_payload_count > 0)
        chart_trace = next(
            item for item in api_result["checks"]
            if item["check"] == "chart_fact_bounded_trace"
        )
        chart_trace_evidence = _chart_trace_evidence(app_data_dir)
        chart_trace["evidence"]["physical_page_trace"] = chart_trace_evidence
        chart_trace["passed"] = bool(
            chart_trace["passed"] and chart_trace_evidence["page_5_read"]
        )
        api_result["failed"] = [
            item["check"] for item in api_result["checks"]
            if not item["passed"]
        ]
        api_result["passed"] = sum(
            item["passed"] for item in api_result["checks"]
        )

        node_env = app_environment()
        if playwright_module:
            node_env["PLAYWRIGHT_MODULE"] = playwright_module
        milestone_started = time.monotonic()
        browser_call_offset = len(proxy.calls)
        completed = subprocess.run(
            [
                node,
                str(FIXTURE_DIR / "browser.cjs"),
                f"http://127.0.0.1:{app_port}",
                str(PILOT_PDF),
                str(browser_path),
            ],
            cwd=app_dir,
            env=node_env,
            capture_output=True,
            text=True,
            timeout=150,
            check=False,
        )
        if browser_path.is_file():
            browser_result = json.loads(browser_path.read_text())
        elif completed.returncode:
            browser_result = {
                "status": "failed",
                "error": (completed.stderr or completed.stdout)[-1500:],
            }
        browser_result["runner_exit_code"] = completed.returncode
        if completed.returncode != 0 and browser_result.get("status") == "passed":
            browser_result["status"] = "failed"
            browser_result["error"] = "browser fixture exited with a nonzero status"
        browser_model_calls = proxy.calls_from(browser_call_offset)
        milestone_seconds["browser"] = round(time.monotonic() - milestone_started, 3)

        # Save workspace state before restarting the app. The data directory
        # remains the same across the runner-owned restart.
        if app_process:
            _stop_owned_process(app_process)
            app_process = None
            if app_log:
                app_log.close()
                app_log = None

        app_process, restart_log = start_app(restart_log_path)
        workspace_probe.history(restarted=True)
        workspace_checks.extend(workspace_probe.checks[len(workspace_checks):])
    except Exception as error:
        errors.append(f"{type(error).__name__}: {str(error)[:1000]}")
    finally:
        if app_process is not None:
            _stop_owned_process(app_process)
        for log in (app_log, restart_log):
            if log:
                log.close()

        if proxy is not None:
            gemma_calls = proxy.successful_call_count
            image_payload_count = proxy.image_payload_count
            proxy.close()
        else:
            gemma_calls = 0
            image_payload_count = 0

        if gemma_process is not None:
            _stop_owned_process(gemma_process)
        if gemma_log:
            gemma_log.close()

    api_result.setdefault("checks", [
        {
            "check": check_id,
            "passed": False,
            "evidence": {"reason": "live API verification did not complete"},
        }
        for check_id in API_CHECK_IDS
    ])
    api_result.setdefault("passed", 0)
    api_result.setdefault("total", len(API_CHECK_IDS))
    api_result.setdefault(
        "failed",
        [check["check"] for check in api_result["checks"] if not check["passed"]],
    )

    workspace_result = _summarize(workspace_checks, WORKSPACE_CHECK_IDS)
    saved_trace_metrics = _saved_trace_metrics(app_data_dir)
    saved_trace_by_question = saved_trace_metrics["by_question"]
    api_checks = {check["check"]: check for check in api_result["checks"]}
    chart_ids = ("chart_fact", "chart_fact_bounded_trace")
    abstention_ids = (
        "unsupported_vendor_serial_abstention",
        "abstention_bounded_trace",
    )
    milestones = {
        "chart_grounding": {
            "passed": (
                all(api_checks.get(check_id, {}).get("passed") for check_id in chart_ids)
                and proxy is not None
                and proxy.chart_image_payload_count > 0
            ),
            "checks": list(chart_ids),
            "chart_question_image_requests": (
                proxy.chart_image_payload_count if proxy is not None else 0
            ),
            "physical_page_trace": chart_trace_evidence if "chart_trace_evidence" in locals() else None,
            "elapsed_seconds": None,
            "elapsed_scope": "not measured separately from the complete API fixture",
            "api_suite_elapsed_seconds": milestone_seconds.get("api"),
            "model_request_elapsed_seconds": round(
                sum(call["elapsed_s"] for call in chart_model_calls), 3
            ),
            "model_tool_call_declarations": _sum_tool_call_declarations(chart_model_calls),
            "model_tool_call_declarations_source": "parsed upstream response bodies; null if a body was not parseable",
            "app_trace_action_counts": saved_trace_by_question.get("chart_question", {}),
            "verification_retries": 0,
            "verification_human_interventions": 0,
        },
        "unsupported_question_abstention": {
            "passed": all(
                api_checks.get(check_id, {}).get("passed")
                for check_id in abstention_ids
            ),
            "checks": list(abstention_ids),
            "elapsed_seconds": None,
            "elapsed_scope": "not measured separately from the complete API fixture",
            "api_suite_elapsed_seconds": milestone_seconds.get("api"),
            "model_request_elapsed_seconds": round(
                sum(call["elapsed_s"] for call in abstention_model_calls), 3
            ),
            "model_tool_call_declarations": _sum_tool_call_declarations(abstention_model_calls),
            "model_tool_call_declarations_source": "parsed upstream response bodies; null if a body was not parseable",
            "app_trace_action_counts": saved_trace_by_question.get(
                "unsupported_serial_question", {}
            ),
            "verification_retries": 0,
            "verification_human_interventions": 0,
        },
        "browser_verification": {
            "passed": _browser_result_passed(
                browser_result, browser_result.get("runner_exit_code", 1)
            ),
            "status": browser_result.get("status", "unrun"),
            "elapsed_seconds": milestone_seconds.get("browser"),
            "frozen_check_names": list(browser_result.get("checks", {}).keys()),
            "model_tool_call_declarations": _sum_tool_call_declarations(browser_model_calls),
            "model_tool_call_declarations_source": "parsed upstream response bodies; null if a body was not parseable",
            "app_trace_action_counts": {
                "table_question": saved_trace_by_question.get("browser_table_question", {}),
                "follow_up_question": saved_trace_by_question.get("browser_follow_up_question", {}),
            },
            "verification_retries": 0,
            "verification_human_interventions": 0,
        },
    }
    api_path.write_text(json.dumps(api_result, indent=2) + "\n")
    workspace_path.write_text(json.dumps(workspace_result, indent=2) + "\n")

    result = {
        "snapshot": str(snapshot),
        "staged_app": str(app_dir),
        "api_checks": api_result["checks"],
        "api_passed": api_result["passed"],
        "api_total": api_result["total"],
        "api_result": str(api_path),
        "workspace_checks": workspace_result["checks"],
        "workspace_passed": workspace_result["passed"],
        "workspace_total": workspace_result["total"],
        "workspace_result": str(workspace_path),
        "browser": browser_result,
        "browser_result": str(browser_path),
        "milestones": milestones,
        "smoke_fixture_exit_code": smoke_exit_code,
        "frozen_check_fixtures": {
            "api": {
                "path": str(FIXTURE_DIR / "smoke.py"),
                "sha256": _file_sha256(FIXTURE_DIR / "smoke.py"),
                "check_names": list(API_CHECK_IDS),
            },
            "saved_workspace": {
                "path": str(FIXTURE_DIR / "workspace.py"),
                "sha256": _file_sha256(FIXTURE_DIR / "workspace.py"),
                "check_names": list(WORKSPACE_CHECK_IDS),
            },
            "browser": {
                "path": str(FIXTURE_DIR / "browser.cjs"),
                "sha256": _file_sha256(FIXTURE_DIR / "browser.cjs"),
                "check_names": list(browser_result.get("checks", {}).keys()),
            },
        },
        "elapsed_seconds": round(time.monotonic() - verification_started, 3),
        "elapsed_scope": "from model startup through app checks, cleanup, and report assembly",
        "gemma_calls": gemma_calls,
        "gemma_calls_semantics": "successful upstream HTTP POST responses",
        "gemma_image_payloads": image_payload_count,
        "chart_question_image_requests": (
            proxy.chart_image_payload_count if proxy is not None else 0
        ),
        "snapshot_app_sha256": _file_sha256(snapshot / "app.py"),
        "staged_app_sha256": _file_sha256(app_dir / "app.py"),
        "snapshot_runnable_code_sha256": _runnable_code_sha256(snapshot),
        "staged_app_runnable_code_sha256": _runnable_code_sha256(app_dir),
        "tool_calls": None,
        "tool_calls_measurement": {
            "status": "unmeasured as a single merged count",
            "reason": "Model function-call declarations and saved app trace actions are reported separately.",
        },
        "model_tool_call_declarations": (
            _sum_tool_call_declarations(proxy.calls) if proxy is not None else None
        ),
        "model_tool_call_declarations_source": "upstream response-body tool_calls declarations; declarations do not establish execution; null if any response body was not parseable",
        "app_trace_action_counts": saved_trace_metrics,
        "app_trace_action_counts_source": "action fields in saved app conversation trace arrays",
        "verification_retries": 0,
        "verification_human_interventions": 0,
        "verification_metrics_scope": "this verifier invocation only",
        "gemma_log": str(gemma_log_path),
        "gemma_request_log": str(proxy_log_path),
        "errors": errors,
        "passed": (
            not errors
            and smoke_exit_code == 0
            and api_result["passed"] == len(API_CHECK_IDS)
            and workspace_result["passed"] == len(WORKSPACE_CHECK_IDS)
            and _browser_result_passed(
                browser_result, browser_result.get("runner_exit_code", 1)
            )
            and gemma_calls > 0
        ),
    }
    (result_dir / "result.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument(
        "--gemma-command-file",
        type=Path,
        default=DEFAULT_GEMMA_COMMAND_FILE,
    )
    args = parser.parse_args()

    command = json.loads(args.gemma_command_file.read_text())
    result = verify_snapshot(
        args.snapshot,
        args.result_dir,
        gemma_command=command,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(_main())
