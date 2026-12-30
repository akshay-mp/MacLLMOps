"""Tests for SEARCH/REPLACE parsing, fuzzy fallback, and FULL_FILE truncation guards."""

from __future__ import annotations

import pytest

from local_worker_mcp.patcher import (
    PatchApplyError,
    PatchParseError,
    apply_edits_in_memory,
    build_search_replace_from_diff,
    parse_model_edits,
)


def test_exact_search_replace_succeeds() -> None:
    src = "def add(a, b):\n    return a - b\n"
    raw = (
        "<<<<<<< SEARCH math_utils.py\n"
        "def add(a, b):\n"
        "    return a - b\n"
        "=======\n"
        "def add(a, b):\n"
        "    return a + b\n"
        ">>>>>>> REPLACE"
    )
    ops = parse_model_edits(raw, full_file_paths=set())
    updated = apply_edits_in_memory(
        ops=ops,
        base_snapshot={"math_utils.py": src},
        allowed_files={"math_utils.py"},
        instruction="Fix add function",
    )
    assert updated["math_utils.py"] == "def add(a, b):\n    return a + b\n"


def test_trailing_whitespace_fuzzy_fallback_preserves_python_indent() -> None:
    src = "class Store:\n    def get(self):   \n        return 1\n"
    raw = (
        "<<<<<<< SEARCH store.py\n"
        "    def get(self):\n"
        "        return 1\n"
        "=======\n"
        "    def get(self):\n"
        "        return 2\n"
        ">>>>>>> REPLACE"
    )
    ops = parse_model_edits(raw, full_file_paths=set())
    updated = apply_edits_in_memory(
        ops=ops,
        base_snapshot={"store.py": src},
        allowed_files={"store.py"},
        instruction="Return 2",
    )
    assert "        return 2\n" in updated["store.py"]

    # Indentation mismatch MUST NOT fuzzy-match in Python
    bad_indent = (
        "<<<<<<< SEARCH store.py\n"
        "def get(self):\n"
        "    return 1\n"
        "=======\n"
        "def get(self):\n"
        "    return 2\n"
        ">>>>>>> REPLACE"
    )
    bad_ops = parse_model_edits(bad_indent, full_file_paths=set())
    with pytest.raises(PatchApplyError, match="did not match"):
        apply_edits_in_memory(
            ops=bad_ops,
            base_snapshot={"store.py": src},
            allowed_files={"store.py"},
            instruction="Return 2",
        )


def test_ambiguous_multiple_match_rejected() -> None:
    src = "x = 1\ny = 2\nx = 1\n"
    raw = (
        "<<<<<<< SEARCH dup.py\n"
        "x = 1\n"
        "=======\n"
        "x = 9\n"
        ">>>>>>> REPLACE"
    )
    ops = parse_model_edits(raw, full_file_paths=set())
    with pytest.raises(PatchApplyError, match="Ambiguous SEARCH block"):
        apply_edits_in_memory(
            ops=ops,
            base_snapshot={"dup.py": src},
            allowed_files={"dup.py"},
            instruction="Change x",
        )


def test_full_file_truncation_guards() -> None:
    long_src = "\n".join(f"line_{i} = {i}" for i in range(40)) + "\n"

    # Placeholder comment rejected
    placeholder_raw = (
        "<<<<<<< FULL_FILE mod.py\n"
        "line_0 = 0\n"
        "# ... existing code ...\n"
        ">>>>>>> END_FULL_FILE"
    )
    ops = parse_model_edits(placeholder_raw, full_file_paths={"mod.py"})
    with pytest.raises(PatchApplyError, match="placeholder"):
        apply_edits_in_memory(
            ops=ops,
            base_snapshot={"mod.py": long_src},
            allowed_files={"mod.py"},
            instruction="Update line 0",
        )

    # >50% line drop without delete intent rejected
    short_raw = (
        "<<<<<<< FULL_FILE mod.py\n"
        "line_0 = 99\n"
        "line_1 = 1\n"
        ">>>>>>> END_FULL_FILE"
    )
    ops2 = parse_model_edits(short_raw, full_file_paths={"mod.py"})
    with pytest.raises(PatchApplyError, match=">50% drop"):
        apply_edits_in_memory(
            ops=ops2,
            base_snapshot={"mod.py": long_src},
            allowed_files={"mod.py"},
            instruction="Update line 0",
        )

    # FULL_FILE rejected when file is not in full_file_paths (>150 lines)
    with pytest.raises(PatchParseError, match=">150 lines"):
        parse_model_edits(short_raw, full_file_paths=set())


def test_build_search_replace_from_diff_roundtrips() -> None:
    old = "a = 1\nb = 2\nc = 3\n"
    new = "a = 1\nb = 20\nc = 3\n"
    sr = build_search_replace_from_diff(old, new, "app.py")
    ops = parse_model_edits(sr, full_file_paths=set())
    updated = apply_edits_in_memory(
        ops=ops,
        base_snapshot={"app.py": old},
        allowed_files={"app.py"},
        instruction="Update b",
    )
    assert updated["app.py"] == new
