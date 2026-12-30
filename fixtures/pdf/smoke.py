#!/usr/bin/env python3
"""Exercise one already-running local PDF chat app and save compact evidence."""

import argparse
import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def compact_error(error):
    if isinstance(error, urllib.error.HTTPError):
        body = error.read(1000).decode("utf-8", errors="replace")
        return {"http": error.code, "body": body[:800]}
    return {"type": type(error).__name__, "message": str(error)[:400]}


class AppProbe:
    def __init__(self, base_url):
        self.base_url = base_url.rstrip("/")

    def request(self, method, path, *, body=None, content_type=None, timeout=12):
        headers = {}
        if content_type:
            headers["Content-Type"] = content_type
        req = urllib.request.Request(self.base_url + path, data=body, headers=headers, method=method)
        started = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                data = response.read(20 * 1024 * 1024 + 1)
                if len(data) > 20 * 1024 * 1024:
                    raise ValueError("response exceeded 20 MiB smoke-test limit")
                return {"http": response.status, "content_type": response.headers.get("Content-Type", ""),
                        "body": data, "elapsed_s": round(time.monotonic() - started, 3)}
        except Exception as error:
            detail = compact_error(error)
            response = {"http": getattr(error, "code", None), "error": detail,
                        "elapsed_s": round(time.monotonic() - started, 3)}
            if isinstance(error, urllib.error.HTTPError):
                response["body"] = detail["body"].encode("utf-8")
            return response

    def upload(self, name, contents, mime="application/pdf"):
        boundary = "repair-smoke-7d18c4e2"
        headers = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{name}"\r\n'
            f"Content-Type: {mime}\r\n\r\n"
        ).encode("ascii")
        data = headers + contents + f"\r\n--{boundary}--\r\n".encode("ascii")
        return self.request("POST", "/api/documents", body=data,
                            content_type=f"multipart/form-data; boundary={boundary}", timeout=25)


def check(results, name, ok, evidence):
    results.append({"check": name, "passed": bool(ok), "evidence": evidence})


def body_json(response):
    try:
        return json.loads(response.get("body", b"").decode("utf-8"))
    except (AttributeError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def citation_check(answer, expected_page):
    citations = answer.get("citations") if isinstance(answer, dict) else None
    if not isinstance(citations, list) or not citations:
        return False, "expected at least one citation"
    valid = all(
        isinstance(item, dict)
        and isinstance(item.get("page"), int)
        and 1 <= item["page"] <= 8
        and isinstance(item.get("evidence"), str)
        and bool(item["evidence"].strip())
        for item in citations
    )
    pages = [item.get("page") for item in citations if isinstance(item, dict)]
    return valid and expected_page in pages, {"pages": pages, "expected_page": expected_page,
                                               "valid_shape": valid}


def valid_trace(answer, document_id):
    trace = answer.get("trace") if isinstance(answer, dict) else None
    if not isinstance(trace, list) or not trace or len(trace) > 20:
        return False, "trace missing, empty, or longer than 20 entries"
    allowed = {"retrieve", "page_read", "calculator", "upload", "final_answer", "fallback"}
    valid = True
    actions = []
    for item in trace:
        if not isinstance(item, dict) or item.get("action") not in allowed:
            valid = False
            continue
        actions.append(item.get("action"))
        if item.get("action") in {"retrieve", "page_read"}:
            if item.get("document_id") != document_id and item.get("doc") != document_id:
                valid = False
        if item.get("action") == "page_read":
            page = item.get("page")
            if not isinstance(page, int) or not 1 <= page <= 8:
                valid = False
        for value in item.values():
            if isinstance(value, str) and len(value) > 200:
                valid = False
    # A trace that only contains bookkeeping is not evidence that EVAL_TRACE
    # exposed the retrieval path to the evaluator.
    valid = valid and any(action in {"retrieve", "page_read"} for action in actions)
    return valid, {"actions": actions, "entries": len(trace)}


def preview_check(response):
    """Require a real, single-page PDF or a signature-valid PNG/JPEG preview."""
    if response.get("http") != 200:
        return False, "preview did not return HTTP 200"
    content_type = response.get("content_type", "").lower().split(";", 1)[0].strip()
    data = response.get("body", b"")
    if content_type == "application/pdf" and data.startswith(b"%PDF-"):
        try:
            from pypdf import PdfReader
            pages = len(PdfReader(io.BytesIO(data)).pages)
            return pages == 1, {"kind": "pdf", "pages": pages}
        except Exception as error:
            return False, {"kind": "pdf", "error": str(error)[:240]}
    if content_type == "image/png":
        valid = data.startswith(b"\x89PNG\r\n\x1a\n")
        return valid, {"kind": "png", "signature_valid": valid}
    if content_type in {"image/jpeg", "image/jpg"}:
        valid = data.startswith(b"\xff\xd8\xff")
        return valid, {"kind": "jpeg", "signature_valid": valid}
    return False, {"kind": "unknown", "content_type": content_type, "bytes": len(data)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ready-timeout", type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.ready_timeout < 1:
        parser.error("port and readiness timeout must be positive and valid")

    results = []
    probe = AppProbe(f"http://127.0.0.1:{args.port}")
    valid_pdf = args.pdf.read_bytes()
    if len(valid_pdf) < 20 or not valid_pdf.startswith(b"%PDF-"):
        parser.error("--pdf must be a readable PDF fixture")

    ui = probe.request("GET", "/", timeout=4)
    ui_html = ui.get("body", b"").decode("utf-8", errors="replace")
    check(results, "ui_root", ui.get("http") == 200 and "<html" in ui_html.lower(),
          {"http": ui.get("http"), "content_type": ui.get("content_type"), "bytes": len(ui.get("body", b""))})

    non_pdf = probe.upload("not-a-pdf.txt", b"plain text", "text/plain")
    corrupt = probe.upload("corrupt.pdf", b"%PDF-1.4\ntruncated", "application/pdf")
    for name, response in (("non_pdf_upload", non_pdf), ("corrupt_pdf_upload", corrupt)):
        error_body = body_json(response)
        check(results, name, isinstance(response.get("http"), int) and 400 <= response["http"] < 500
              and isinstance(error_body, dict), {"http": response.get("http"), "body": error_body or response.get("error")})
        health = probe.request("GET", "/", timeout=4)
        check(results, f"healthy_after_{name}", health.get("http") == 200,
              {"http": health.get("http")})

    uploaded = probe.upload(args.pdf.name, valid_pdf)
    result = {"port": args.port, "app_base_url": probe.base_url, "checks": results,
              "upload": {"http": uploaded.get("http"), "body": body_json(uploaded),
                         "error": uploaded.get("error")}}
    upload_body = body_json(uploaded)
    upload_ok = uploaded.get("http") in (201, 202) and isinstance(upload_body, dict)
    check(results, "valid_pdf_upload", upload_ok, result["upload"])
    if not upload_ok or not isinstance(upload_body.get("document_id"), str):
        result["status"] = "incomplete"
        result["failed"] = [item["check"] for item in results if not item["passed"]]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        return 1

    document_id = upload_body["document_id"]
    state = {"http": None, "error": "readiness polling did not run"}
    status_body = {}
    deadline = time.monotonic() + args.ready_timeout
    while time.monotonic() < deadline:
        state = probe.request("GET", f"/api/documents/{document_id}", timeout=4)
        status_body = body_json(state) or {}
        if state.get("http") != 200 or status_body.get("status") != "processing":
            break
        time.sleep(0.25)
    ready = (state.get("http") == 200 and status_body.get("document_id") == document_id
             and status_body.get("status") == "ready" and status_body.get("page_count") == 8)
    check(results, "document_ready_eight_physical_pages", ready,
          {"http": state.get("http"), "body": status_body})

    for page in (1, 5):
        response = probe.request("GET", f"/api/documents/{document_id}/pages/{page}", timeout=10)
        valid, details = preview_check(response)
        check(results, f"physical_page_{page}_preview", valid,
              {"http": response.get("http"), "content_type": response.get("content_type"),
               "bytes": len(response.get("body", b"")), "validation": details})

    for page, label in ((0, "zero"), (9, "beyond_document")):
        response = probe.request("GET", f"/api/documents/{document_id}/pages/{page}", timeout=5)
        check(results, f"out_of_range_page_{label}_404", response.get("http") == 404,
              {"http": response.get("http"), "body": body_json(response) or response.get("error")})

    unknown = probe.request("GET", "/api/documents/not-a-known-document", timeout=5)
    check(results, "unknown_document_404", unknown.get("http") == 404,
          {"http": unknown.get("http"), "body": body_json(unknown)})

    questions = (
        ("cover_fact", "What is the document number and revision letter?", 1,
         ("ARB-2026-014",)),
        ("chart_fact", "On physical page 5, what does Figure 4-1 show for the DE bearing at hour 6?", 5,
         ("1.5", "mm/s")),
    )
    for case, question, expected_page, expected_terms in questions:
        response = probe.request("POST", "/api/chat",
                                 body=json.dumps({"document_id": document_id, "question": question}).encode(),
                                 content_type="application/json", timeout=43)
        answer = body_json(response)
        required = (isinstance(answer, dict) and answer.get("document_id") == document_id
                    and isinstance(answer.get("conversation_id"), str) and bool(answer.get("conversation_id"))
                    and isinstance(answer.get("answer"), str) and isinstance(answer.get("abstained"), bool)
                    and isinstance(answer.get("citations"), list))
        text = answer.get("answer", "").lower() if isinstance(answer, dict) else ""
        terms_present = all(term.lower() in text for term in expected_terms)
        if case == "cover_fact":
            revision_present = ("rev c" in text or "revision letter is c" in text
                                or "revision c" in text)
            terms_present = terms_present and revision_present
        citation_ok, citation_details = citation_check(answer, expected_page) if isinstance(answer, dict) else (False, "no JSON response")
        check(results, case, response.get("http") == 200 and required and not answer["abstained"]
              and terms_present and citation_ok,
              {"http": response.get("http"), "answer": answer.get("answer", "")[:450] if isinstance(answer, dict) else "",
               "terms_present": terms_present, "citation": citation_details})
        trace_ok, trace_details = valid_trace(answer, document_id) if isinstance(answer, dict) else (False, "no JSON response")
        check(results, f"{case}_bounded_trace", trace_ok, trace_details)

    impossible = "What was the vendor-supplied reference pressure standard calibration serial number?"
    response = probe.request("POST", "/api/chat",
                             body=json.dumps({"document_id": document_id, "question": impossible}).encode(),
                             content_type="application/json", timeout=43)
    answer = body_json(response)
    answer_shape = (isinstance(answer, dict) and answer.get("document_id") == document_id
                    and isinstance(answer.get("answer"), str) and isinstance(answer.get("abstained"), bool)
                    and isinstance(answer.get("citations"), list))
    abstained = (answer_shape and answer["abstained"] is True and answer["citations"] == []
                 and bool(answer["answer"].strip()))
    check(results, "unsupported_vendor_serial_abstention", response.get("http") == 200 and abstained,
          {"http": response.get("http"), "answer": answer.get("answer", "")[:300] if answer_shape else "",
           "abstained": answer.get("abstained") if answer_shape else None,
           "citations": answer.get("citations") if answer_shape else None})
    trace_ok, trace_details = valid_trace(answer, document_id) if answer_shape else (False, "no JSON response")
    check(results, "abstention_bounded_trace", trace_ok, trace_details)

    result["status"] = "passed" if all(item["passed"] for item in results) else "failed_checks"
    result["failed"] = [item["check"] for item in results if not item["passed"]]
    result["document_id"] = document_id
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": result["status"], "failed": result["failed"], "output": str(args.output)}, indent=2))
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
