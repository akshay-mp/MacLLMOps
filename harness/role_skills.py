"""Pin small, trusted local role guidance for the lifetime of a run."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .records import read_record, write_record


_VERSION = 1
_MAX_SKILL_BYTES = 4096
_ROLE_FILES = {
    "planner": "planner/SKILL.md",
    "task-breaker": "task-breaker/SKILL.md",
    "critic": "critic/SKILL.md",
    "worker": "worker/SKILL.md",
    "repair": "repair/SKILL.md",
}
_SKILLS_DIR = Path(__file__).resolve().parent / "skills"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_bundled() -> dict[str, str]:
    pinned: dict[str, str] = {}
    for role, relative in _ROLE_FILES.items():
        path = _SKILLS_DIR / relative
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError(f"Bundled {role} role skill is empty.")
        if len(text.encode("utf-8")) > _MAX_SKILL_BYTES:
            raise ValueError(f"Bundled {role} role skill exceeds {_MAX_SKILL_BYTES} bytes.")
        pinned[role] = text
    return pinned


def _record(texts: dict[str, str]) -> dict[str, Any]:
    return {
        "version": _VERSION,
        "roles": {
            role: {"text": text, "sha256": _digest(text)}
            for role, text in texts.items()
        },
    }


def _validate_record(value: Any) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != {"version", "roles"}:
        raise ValueError("Pinned role skills record has an invalid schema.")
    if value.get("version") != _VERSION:
        raise ValueError("Pinned role skills record version is unsupported.")
    roles = value.get("roles")
    if not isinstance(roles, dict) or set(roles) != set(_ROLE_FILES):
        raise ValueError("Pinned role skills must contain exactly the supported roles.")
    texts: dict[str, str] = {}
    for role in _ROLE_FILES:
        item = roles[role]
        if not isinstance(item, dict) or set(item) != {"text", "sha256"}:
            raise ValueError(f"Pinned {role} role skill has an invalid schema.")
        text = item.get("text")
        digest = item.get("sha256")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Pinned {role} role skill text is invalid.")
        if len(text.encode("utf-8")) > _MAX_SKILL_BYTES:
            raise ValueError(f"Pinned {role} role skill exceeds {_MAX_SKILL_BYTES} bytes.")
        if not isinstance(digest, str) or digest != _digest(text):
            raise ValueError(f"Pinned {role} role skill hash does not match its text.")
        texts[role] = text
    return texts


def pin_role_skills(run_dir: Path) -> dict[str, str]:
    """Return this run's pinned role guidance, creating a pin for legacy runs."""
    run_dir = Path(run_dir)
    pin_path = run_dir / "role-skills.json"
    if pin_path.exists():
        if pin_path.is_symlink() or not pin_path.is_file():
            raise ValueError("Pinned role skills path must be a regular file.")
        return _validate_record(read_record(pin_path))

    run_dir.mkdir(parents=True, exist_ok=True)
    texts = _read_bundled()
    write_record(pin_path, _record(texts))
    return texts

