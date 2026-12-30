"""Black-box operator checks for saved documents and chats across restart."""
import importlib.util
import json

spec = importlib.util.spec_from_file_location("smoke_library", "/private/tmp/pdf-repair-smoke-20261125.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

class WorkspaceProbe:
    def __init__(self, base):
        self.probe = S.AppProbe(base)
        self.checks = []
        self.doc = None
        self.other = None
        self.conversation = None
        self.first = None
        self.second = None

    def record(self, name, passed, evidence):
        self.checks.append({"check": name, "passed": bool(passed), "evidence": evidence})

    def get(self, path):
        response = self.probe.request("GET", path, timeout=8)
        return response.get("http"), S.body_json(response) or {}

    def list_fresh(self):
        status, body = self.get("/api/documents")
        self.record("fresh_list_empty", status == 200 and body.get("documents") == [],
                    {"status": status, "body": body})

    def ask(self, doc_id, question, conversation=None):
        payload = {"document_id": doc_id, "question": question}
        if conversation:
            payload["conversation_id"] = conversation
        response = self.probe.request("POST", "/api/chat", body=json.dumps(payload).encode(),
                                      content_type="application/json", timeout=30)
        return response.get("http"), S.body_json(response) or {}

    def set_up(self, pilot, second_pdf):
        import time
        for attr, file in (("doc", pilot), ("other", second_pdf)):
            upload = self.probe.upload(file.name, file.read_bytes())
            body = S.body_json(upload) or {}
            doc_id = body.get("document_id")
            if upload.get("http") in (201, 202) and doc_id:
                setattr(self, attr, doc_id)
                for _ in range(18):
                    status, state = self.get(f"/api/documents/{doc_id}")
                    if status != 200 or state.get("status") != "processing":
                        break
                    time.sleep(0.25)
        status, listed = self.get("/api/documents")
        docs = listed.get("documents") or []
        labs = {doc.get("document_id"): doc.get("filename") for doc in docs if isinstance(doc, dict)}
        self.record("two_doc_records_keep_names", status == 200 and self.doc and self.other
                    and self.doc != self.other and labs.get(self.doc) == pilot.name
                    and labs.get(self.other) == second_pdf.name, {"status": status, "ids_to_names": labs})
        if not self.doc or not self.other:
            return
        self.question = "What is the document number and revision letter?"
        self.follow_up = "Which physical page shows that revision?"
        status, first = self.ask(self.doc, self.question)
        self.first = first
        self.conversation = first.get("conversation_id")
        self.record("chat_id_for_saving", status == 200 and isinstance(self.conversation, str)
                    and bool(self.conversation) and isinstance(first.get("answer"), str),
                    {"status": status, "conversation_id": self.conversation})
        if not self.conversation:
            return
        status, second = self.ask(self.doc, self.follow_up, self.conversation)
        self.second = second
        self.record("follow_up_uses_same_chat", status == 200 and second.get("conversation_id") == self.conversation,
                    {"status": status, "conversation_id": second.get("conversation_id")})
        other_status, wrong = self.get(f"/api/documents/{self.other}/conversations/{self.conversation}")
        self.record("cross_document_history_404", other_status == 404, {"status": other_status, "body": wrong})
        self.history(restarted=False)

    def history(self, restarted):
        prefix = "restart" if restarted else "live"
        if not self.doc or not self.other or not self.conversation:
            self.record(f"{prefix}_listing", False, "Missing prerequisite records")
            self.record(f"{prefix}_saved_turns", False, "Missing prerequisite records")
            return
        code, all_docs = self.get("/api/documents")
        ids = {item.get("document_id") for item in all_docs.get("documents", []) if isinstance(item, dict)}
        a_code, mine = self.get(f"/api/documents/{self.doc}/conversations")
        b_code, other = self.get(f"/api/documents/{self.other}/conversations")
        listed = lambda value: {item.get("conversation_id") for item in value.get("conversations", []) if isinstance(item, dict)}
        self.record(f"{prefix}_listing", code == a_code == b_code == 200
                    and {self.doc, self.other} <= ids and self.conversation in listed(mine)
                    and self.conversation not in listed(other),
                    {"http": [code, a_code, b_code], "mine": mine, "other": other})
        code, history = self.get(f"/api/documents/{self.doc}/conversations/{self.conversation}")
        turns = history.get("turns", [])
        expected = [(self.question, self.first), (self.follow_up, self.second)]
        matches = isinstance(turns, list) and len(turns) == 2 and all(
            isinstance(turn, dict) and isinstance(answer, dict) and turn.get("question") == question
            and turn.get("answer") == answer.get("answer") and turn.get("citations") == answer.get("citations")
            and turn.get("abstained") == answer.get("abstained")
            for turn, (question, answer) in zip(turns, expected)
        )
        self.record(f"{prefix}_saved_turns", code == 200 and history.get("document_id") == self.doc
                    and history.get("conversation_id") == self.conversation and matches,
                    {"status": code, "turn_count": len(turns) if isinstance(turns, list) else None, "matches": matches})
