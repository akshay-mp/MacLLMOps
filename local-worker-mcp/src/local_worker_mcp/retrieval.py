"""Corpus-size-safe FTS5 BM25 rescue retrieval, delta cards, and abstention gate."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from local_worker_mcp.config import estimate_tokens, truncate_to_token_budget
from local_worker_mcp.db import LocalWorkerDB

_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "def",
        "do",
        "else",
        "err",
        "error",
        "fail",
        "failed",
        "file",
        "files",
        "fix",
        "for",
        "from",
        "if",
        "import",
        "in",
        "int",
        "is",
        "it",
        "line",
        "none",
        "not",
        "of",
        "on",
        "or",
        "py",
        "return",
        "self",
        "str",
        "test",
        "that",
        "the",
        "this",
        "to",
        "true",
        "false",
        "update",
        "with",
    }
)


def tokenize_code_text(text: str) -> list[str]:
    """Extract normalized code/path/symbol tokens safe for FTS5 quoting and overlap scoring."""
    raw_tokens = _TOKEN_RE.findall(text)
    seen: set[str] = set()
    tokens: list[str] = []
    for raw in raw_tokens:
        # Strip leading/trailing punctuation artifacts like ':' or '.'
        tok = raw.strip(".:/-").lower()
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)
        # Also split compound identifiers/paths (foo_bar -> foo, bar; a/b.py -> a, b)
        if any(sep in tok for sep in ("_", "/", ".", "-", ":")):
            for part in re.split(r"[_/.\-:]+", tok):
                part_clean = part.strip()
                if len(part_clean) >= 2 and part_clean not in _STOPWORDS and part_clean not in seen:
                    seen.add(part_clean)
                    tokens.append(part_clean)
    return tokens


def build_fts5_or_query(tokens: list[str], max_terms: int = 32) -> str:
    """Escape and double-quote tokens into an FTS5-safe OR query."""
    quoted: list[str] = []
    for tok in tokens[:max_terms]:
        escaped = tok.replace('"', '""')
        if escaped:
            quoted.append(f'"{escaped}"')
    return " OR ".join(quoted)


def build_delta_card(
    *,
    error_signature: str,
    root_cause_note: str,
    winning_search_replace: str,
    max_tokens: int = 200,
) -> str:
    """Build a compact delta card capped to `max_tokens`."""
    sig = error_signature.strip() or "(no signature)"
    cause = root_cause_note.strip() or "(verified rescue fix)"
    hunk = winning_search_replace.strip()
    card = f"Error: {sig}\nRoot cause: {cause}\nFix hunk:\n{hunk}"
    return truncate_to_token_budget(card, max_tokens)


@dataclass(frozen=True)
class RetrievedRescue:
    """A rescue selected for in-context prompt injection."""

    rescue_id: int
    task_id: str
    score: float
    token_coverage: float
    exact_file_overlap: bool
    exact_error_match: bool
    delta_card_text: str


class RescueRetriever:
    """FTS5 BM25 retriever with corpus-size-safe abstention and causal anti-leakage."""

    def __init__(self, db: LocalWorkerDB) -> None:
        self.db = db

    def retrieve(
        self,
        *,
        instruction: str,
        files: list[str],
        error_signature: str = "",
        repo_path: str | None = None,
        top_k: int = 2,
        min_token_coverage: float = 0.25,
        max_rescue_tokens: int = 1500,
        eval_cutoff_ts: int | None = None,
        exclude_commit_sha: str | None = None,
        exclude_task_id: str | None = None,
    ) -> list[RetrievedRescue]:
        """Query verified rescues with FTS5 + metadata boosts and strict abstention."""
        query_text = " ".join([instruction, " ".join(files), error_signature])
        query_tokens = tokenize_code_text(query_text)
        fts_query = build_fts5_or_query(query_tokens)
        if not fts_query:
            return []

        sql = """
            SELECT
                r.rescue_id,
                r.task_id,
                r.repo_path,
                r.files_text,
                r.instruction_text,
                r.error_signature,
                r.root_cause_note,
                r.delta_card_text,
                bm25(rescues_fts) AS raw_bm25
            FROM rescues_fts
            JOIN rescues r ON r.rescue_id = rescues_fts.rowid
            WHERE rescues_fts MATCH ?
              AND r.verify_exit_code = 0
              AND (? IS NULL OR r.source_commit_ts IS NULL OR r.source_commit_ts < ?)
              AND (? IS NULL OR r.source_commit_sha IS NULL OR r.source_commit_sha != ?)
              AND (? IS NULL OR r.task_id != ?)
            ORDER BY raw_bm25 ASC
            LIMIT 25
        """
        params: list[Any] = [
            fts_query,
            eval_cutoff_ts,
            eval_cutoff_ts,
            exclude_commit_sha,
            exclude_commit_sha,
            exclude_task_id,
            exclude_task_id,
        ]
        with self.db.connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return []

        query_token_set = set(query_tokens)
        norm_query_files = {f.strip().lower() for f in files if f.strip()}
        norm_query_sig = error_signature.strip().lower()

        scored: list[RetrievedRescue] = []
        for row in rows:
            rescue_files = {
                f.strip().lower() for f in str(row["files_text"]).splitlines() if f.strip()
            }
            exact_file_overlap = bool(norm_query_files & rescue_files)

            rescue_sig = str(row["error_signature"]).strip().lower()
            exact_error_match = bool(norm_query_sig and rescue_sig and norm_query_sig == rescue_sig)

            rescue_corpus_text = " ".join(
                [
                    str(row["instruction_text"]),
                    str(row["files_text"]),
                    str(row["error_signature"]),
                    str(row["root_cause_note"]),
                    str(row["delta_card_text"]),
                ]
            )
            rescue_token_set = set(tokenize_code_text(rescue_corpus_text))
            overlap = query_token_set & rescue_token_set
            matched_count = len(overlap)

            query_coverage = matched_count / max(len(query_token_set), 1)
            jaccard = matched_count / max(len(query_token_set | rescue_token_set), 1)
            token_coverage = max(query_coverage, jaccard)

            # Corpus-size-safe abstention gate (independent of small-N bm25 IDF clamping)
            admitted = (
                (exact_file_overlap and token_coverage >= 0.15)
                or exact_error_match
                or (matched_count >= 2 and token_coverage >= min_token_coverage)
            )
            if not admitted:
                continue

            # SQLite FTS5 bm25() returns more negative values for stronger matches
            bm25_signal = 1.0 / (1.0 + max(0.0, -float(row["raw_bm25"])))
            bm25_boost = 1.0 - bm25_signal
            same_repo_boost = 0.2 if (repo_path and str(row["repo_path"]) == repo_path) else 0.0
            file_boost = 0.5 if exact_file_overlap else 0.0
            sig_boost = 0.6 if exact_error_match else 0.0
            combined_score = (
                token_coverage + file_boost + sig_boost + same_repo_boost + 0.3 * bm25_boost
            )

            scored.append(
                RetrievedRescue(
                    rescue_id=int(row["rescue_id"]),
                    task_id=str(row["task_id"]),
                    score=round(combined_score, 4),
                    token_coverage=round(token_coverage, 4),
                    exact_file_overlap=exact_file_overlap,
                    exact_error_match=exact_error_match,
                    delta_card_text=str(row["delta_card_text"]),
                )
            )

        scored.sort(key=lambda r: r.score, reverse=True)

        selected: list[RetrievedRescue] = []
        used_tokens = 0
        for item in scored:
            if len(selected) >= top_k:
                break
            card_tokens = estimate_tokens(item.delta_card_text) + 24
            if used_tokens + card_tokens > max_rescue_tokens:
                continue
            selected.append(item)
            used_tokens += card_tokens

        return selected
