"""Relay one bounded post-check coaching request to the local Codex process."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
from queue import Empty, Full
from threading import Event, Thread
import time
from typing import Any, Mapping
from uuid import uuid4

from .coach import make_codex_coach


_REQUESTS = "pi-coach-requests"
_MAX_BYTES = 16_000


@dataclass(frozen=True)
class QueuedCodexCoach:
    """Cloud-side callback. Only bounded public prompt context enters the queue."""

    queue: Any
    timeout_seconds: int = 55

    def __call__(self, context: Mapping[str, object]) -> str | None:
        queue = self.queue
        if isinstance(queue, str):
            from modal import Queue

            queue = Queue.from_id(queue)
        partition = f"reply-{uuid4().hex}"
        expires = time.time() + self.timeout_seconds
        payload = {field: context[field] for field in ("task", "changed_files", "public_feedback") if field in context}
        if len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) > _MAX_BYTES:
            payload.pop("changed_files", None)
            if len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) > _MAX_BYTES:
                return None
        try:
            queue.put({"reply": partition, "expires": expires, "context": payload}, timeout=5,
                      partition=_REQUESTS, partition_ttl=600)
            reply = queue.get(timeout=max(1, expires - time.time()), partition=partition)
        except (Empty, Full, TimeoutError):
            return None
        return reply.strip()[:3000] if isinstance(reply, str) and reply.strip() else None


@contextmanager
def serve_codex_coach(queue: Any, *, workers: int = 4):
    """Serve an ephemeral job's queue. Codex account access stays on this host."""
    if not 1 <= workers <= 8:
        raise ValueError("Use between one and eight local coach workers.")
    stopped = Event()

    def serve() -> None:
        coach = make_codex_coach(timeout_seconds=40)
        while not stopped.is_set():
            try:
                request = queue.get(timeout=1, partition=_REQUESTS)
            except Empty:
                continue
            if not isinstance(request, dict):
                continue
            reply = request.get("reply")
            expires = request.get("expires")
            context = request.get("context")
            if (not isinstance(reply, str) or len(reply) != 38 or not reply.startswith("reply-")
                    or not isinstance(expires, (int, float)) or expires <= time.time()
                    or not isinstance(context, dict)):
                continue
            answer = coach(context)
            if expires > time.time() and not stopped.is_set():
                try:
                    queue.put(answer, timeout=2, partition=reply, partition_ttl=90)
                except (Full, TimeoutError):
                    continue

    threads = [Thread(target=serve, name=f"pi-codex-coach-{index}", daemon=True) for index in range(workers)]
    for thread in threads:
        thread.start()
    try:
        yield
    finally:
        stopped.set()
        deadline = time.monotonic() + 42
        for thread in threads:
            thread.join(max(0, deadline - time.monotonic()))
