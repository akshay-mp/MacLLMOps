"""Strict SEARCH/REPLACE + guarded <=150-line full-file patch engine."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

_SEARCH_BLOCK_RE = re.compile(
    r"<<<<<<< SEARCH\s+([^\r\n]+)\r?\n"
    r"(.*?)\r?\n"
    r"=======\r?\n"
    r"(.*?)\r?\n"
    r">>>>>>> REPLACE",
    re.DOTALL,
)

_FULL_FILE_BLOCK_RE = re.compile(
    r"<<<<<<< FULL_FILE\s+([^\r\n]+)\r?\n"
    r"(.*?)\r?\n"
    r">>>>>>> END_FULL_FILE",
    re.DOTALL,
)

_PLACEHOLDER_RE = re.compile(
    r"(?im)^\s*(#|//)?\s*\.\.\.\s*(existing|rest|unchanged|more|omitted|skip).*$|^\s*\.\.\.\s*$"
)

_DELETE_INTENT_RE = re.compile(
    r"\b(delete|remove|drop|strip|truncate|clear|empty|clean up)\b", re.IGNORECASE
)


class PatchParseError(ValueError):
    """Raised when model output cannot be parsed into valid edits."""


class PatchApplyError(ValueError):
    """Raised when parsed edits fail unique match, truncation, or target checks."""


@dataclass(frozen=True)
class EditOp:
    """Single parsed edit operation."""

    kind: str  # "search_replace" | "full_file"
    path: str
    search_text: str | None
    replace_text: str


def _normalize_line_endings(text: str) -> str:
    return text.replace("\r\n", "\n")


def _rstrip_lines(text: str) -> str:
    return "\n".join(line.rstrip() for line in _normalize_line_endings(text).split("\n"))


def parse_model_edits(
    raw_output: str, *, full_file_paths: set[str] | None = None
) -> list[EditOp]:
    """Parse SEARCH/REPLACE and FULL_FILE blocks from model output."""
    ops: list[EditOp] = []
    for m in _SEARCH_BLOCK_RE.finditer(raw_output):
        ops.append(
            EditOp(
                kind="search_replace",
                path=m.group(1).strip(),
                search_text=_normalize_line_endings(m.group(2)),
                replace_text=_normalize_line_endings(m.group(3)),
            )
        )
    for m in _FULL_FILE_BLOCK_RE.finditer(raw_output):
        path = m.group(1).strip()
        if full_file_paths is not None and path not in full_file_paths:
            raise PatchParseError(
                f"FULL_FILE block emitted for '{path}', which is >150 lines; use SEARCH/REPLACE."
            )
        ops.append(
            EditOp(
                kind="full_file",
                path=path,
                search_text=None,
                replace_text=_normalize_line_endings(m.group(2)),
            )
        )
    if not ops:
        raise PatchParseError(
            "No valid SEARCH/REPLACE or FULL_FILE edit blocks found in model output."
        )
    return ops


def _apply_search_replace_single(content: str, search: str, replace: str, path: str) -> str:
    norm_content = _normalize_line_endings(content)
    norm_search = _normalize_line_endings(search)
    norm_replace = _normalize_line_endings(replace)

    exact_count = norm_content.count(norm_search)
    if exact_count == 1:
        return norm_content.replace(norm_search, norm_replace, 1)
    if exact_count > 1:
        raise PatchApplyError(
            f"Ambiguous SEARCH block in '{path}': matched {exact_count} locations (must match 1)."
        )

    # Python-safe fuzzy fallback: trailing-whitespace normalization ONLY (preserve indentation)
    content_lines = norm_content.split("\n")
    search_lines = norm_search.split("\n")
    stripped_content = [line.rstrip() for line in content_lines]
    stripped_search = [line.rstrip() for line in search_lines]
    n = len(stripped_search)
    if n == 0:
        raise PatchApplyError(f"Empty SEARCH block for '{path}'.")

    match_indices: list[int] = []
    for idx in range(len(stripped_content) - n + 1):
        if stripped_content[idx : idx + n] == stripped_search:
            match_indices.append(idx)

    if len(match_indices) == 1:
        start = match_indices[0]
        replace_lines = norm_replace.split("\n")
        updated_lines = content_lines[:start] + replace_lines + content_lines[start + n :]
        return "\n".join(updated_lines)
    if len(match_indices) > 1:
        raise PatchApplyError(
            f"Ambiguous trailing-whitespace SEARCH match in '{path}': "
            f"matched {len(match_indices)} locations."
        )
    raise PatchApplyError(
        f"SEARCH block did not match any lines in '{path}' (exact or trailing-whitespace)."
    )


def _check_full_file_truncation(
    *, old_content: str | None, new_content: str, path: str, instruction: str
) -> None:
    if _PLACEHOLDER_RE.search(new_content):
        raise PatchApplyError(
            f"Rejected FULL_FILE edit for '{path}': placeholder/truncation comment detected."
        )
    if old_content is None:
        return
    old_lines = old_content.splitlines()
    new_lines = new_content.splitlines()
    if len(old_lines) >= 20 and len(new_lines) < len(old_lines) * 0.5:
        if not _DELETE_INTENT_RE.search(instruction):
            raise PatchApplyError(
                f"Rejected FULL_FILE edit for '{path}': line count dropped from "
                f"{len(old_lines)} to {len(new_lines)} (>50% drop without delete intent)."
            )


def apply_edits_in_memory(
    *,
    ops: list[EditOp],
    base_snapshot: dict[str, str | None],
    allowed_files: set[str],
    instruction: str,
) -> dict[str, str]:
    """Validate and apply all parsed edits atomically in memory."""
    working: dict[str, str | None] = dict(base_snapshot)
    touched: set[str] = set()

    for op in ops:
        if op.path not in allowed_files:
            raise PatchApplyError(f"Edit targets file not in task.files: {op.path}")
        if op.kind == "full_file":
            _check_full_file_truncation(
                old_content=working.get(op.path),
                new_content=op.replace_text,
                path=op.path,
                instruction=instruction,
            )
            working[op.path] = op.replace_text
            touched.add(op.path)
        elif op.kind == "search_replace":
            current = working.get(op.path)
            if current is None:
                raise PatchApplyError(
                    f"Cannot apply SEARCH/REPLACE to non-existent file '{op.path}'."
                )
            assert op.search_text is not None
            working[op.path] = _apply_search_replace_single(
                current, op.search_text, op.replace_text, op.path
            )
            touched.add(op.path)
        else:
            raise PatchApplyError(f"Unsupported edit op kind: {op.kind}")

    if not touched:
        raise PatchApplyError("No files were modified by the parsed edits.")

    result: dict[str, str] = {}
    for rel in touched:
        val = working[rel]
        if val is not None:
            result[rel] = val
    return result


def build_unified_diff(
    old_map: dict[str, str | None], new_map: dict[str, str | None]
) -> str:
    """Render deterministic unified diff across modified files."""
    chunks: list[str] = []
    for rel in sorted(set(old_map) | set(new_map)):
        old_text = old_map.get(rel) or ""
        new_text = new_map.get(rel) or ""
        if old_text == new_text:
            continue
        diff_lines = difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
        )
        chunks.append("".join(diff_lines))
    return "".join(chunks)


def build_search_replace_from_diff(
    old_content: str | None, new_content: str | None, rel_path: str
) -> str:
    """Convert a verified file delta into canonical SEARCH/REPLACE blocks for training/cards."""
    if old_content is None and new_content is not None:
        return (
            f"<<<<<<< FULL_FILE {rel_path}\n"
            f"{new_content.rstrip()}\n"
            ">>>>>>> END_FULL_FILE"
        )
    old_lines = (old_content or "").splitlines()
    new_lines = (new_content or "").splitlines()
    sm = difflib.SequenceMatcher(a=old_lines, b=new_lines)
    blocks: list[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        ctx_start = max(0, i1 - 2)
        ctx_end = min(len(old_lines), i2 + 2)
        search_slice = old_lines[ctx_start:ctx_end]
        replace_slice = old_lines[ctx_start:i1] + new_lines[j1:j2] + old_lines[i2:ctx_end]
        blocks.append(
            f"<<<<<<< SEARCH {rel_path}\n"
            + "\n".join(search_slice)
            + "\n=======\n"
            + "\n".join(replace_slice)
            + "\n>>>>>>> REPLACE"
        )
    return "\n".join(blocks)
