"""Fresh stdlib-only repair-task recipes for the round2 training cohort.

The interface intentionally matches ``campaign/holdout_recipes.py``.  The
``VARIANTS`` catalog supplies six distinct faulty starting points per recipe,
for 48 paired repair episodes.  Inputs are synthetic and contain one public
case followed by private cases; callers should keep private cases out of Pi's
workspace.
"""

from __future__ import annotations

import math
from typing import Any


RECIPES: dict[str, dict[str, str]] = {
    "civil-time-offset": {
        "function": "normalize_instants",
        "description": (
            "Parse timestamp strings in ISO form YYYY-MM-DDTHH:MM:SS with Z or "
            "a signed HH:MM offset, convert valid values to UTC, and return one "
            "canonical YYYY-MM-DDTHH:MM:SSZ string per input. Preserve input "
            "positions by returning None for malformed timestamps or offsets."
        ),
        "starter": '''def normalize_instants(payload):
    return [value + "Z" for value in payload.get("values", [])]
''',
        "reference": '''def normalize_instants(payload):
    from datetime import datetime, timezone
    result = []
    for value in payload.get("values", []):
        try:
            if not isinstance(value, str):
                raise ValueError
            text = value[:-1] + "+00:00" if value.endswith("Z") else value
            moment = datetime.fromisoformat(text)
            if moment.tzinfo is None or moment.utcoffset() is None:
                raise ValueError
            result.append(moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        except (ValueError, TypeError, OverflowError):
            result.append(None)
    return result
''',
    },
    "weighted-round-robin": {
        "function": "schedule_weighted",
        "description": (
            "Build a deterministic smooth weighted round-robin schedule from a "
            "mapping of worker names to positive integer weights. Return `slots` "
            "worker names. On each choice add each active weight to its current "
            "score, choose the greatest score with lexical name as the tie-break, "
            "then subtract the active total from the winner. Invalid weights are "
            "ignored; a nonpositive or non-integer slot count returns an empty list."
        ),
        "starter": '''def schedule_weighted(payload):
    workers = payload.get("weights", {})
    return list(workers)[:payload.get("slots", 0)]
''',
        "reference": '''def schedule_weighted(payload):
    weights = payload.get("weights", {})
    slots = payload.get("slots")
    if type(slots) is not int or slots <= 0 or not isinstance(weights, dict):
        return []
    active = {name: weight for name, weight in weights.items()
              if isinstance(name, str) and type(weight) is int and weight > 0}
    if not active:
        return []
    current = {name: 0 for name in active}
    total = sum(active.values())
    result = []
    for _ in range(slots):
        for name, weight in active.items():
            current[name] += weight
        winner = min(active, key=lambda name: (-current[name], name))
        result.append(winner)
        current[winner] -= total
    return result
''',
    },
    "config-overlay": {
        "function": "overlay_config",
        "description": (
            "Recursively merge a base mapping with an ordered list of override "
            "mappings. Nested mappings merge, lists and scalar values replace, "
            "and the exact string `__DELETE__` removes a key. Ignore malformed "
            "override rows, preserve unrelated keys, and do not mutate inputs."
        ),
        "starter": '''def overlay_config(payload):
    result = dict(payload.get("base", {}))
    for layer in payload.get("overrides", []):
        result.update(layer)
    return result
''',
        "reference": '''def overlay_config(payload):
    from copy import deepcopy
    def merge(left, right):
        result = deepcopy(left)
        for key, value in right.items():
            if value == "__DELETE__":
                result.pop(key, None)
            elif isinstance(value, dict) and isinstance(result.get(key), dict):
                result[key] = merge(result[key], value)
            else:
                result[key] = deepcopy(value)
        return result
    base = payload.get("base", {})
    if not isinstance(base, dict):
        base = {}
    result = deepcopy(base)
    for layer in payload.get("overrides", []):
        if isinstance(layer, dict):
            result = merge(result, layer)
    return result
''',
    },
    "unicode-token-spans": {
        "function": "token_spans",
        "description": (
            "Split text into Unicode word tokens and return `{text, start, end}` "
            "records. A token is a maximal run of Unicode letters, combining "
            "marks, or decimal digits, with ASCII or curly apostrophes allowed "
            "only between word characters. `text` is case-folded; start and end "
            "are half-open offsets into the original Python string."
        ),
        "starter": '''def token_spans(payload):
    text = payload.get("text", "")
    return [{"text": word.lower(), "start": i, "end": i + len(word)}
            for i, word in enumerate(text.split())]
''',
        "reference": '''def token_spans(payload):
    import unicodedata
    text = payload.get("text", "")
    if not isinstance(text, str):
        return []
    def word_char(char):
        return unicodedata.category(char)[0] in ("L", "M") or unicodedata.category(char) == "Nd"
    result = []
    index = 0
    while index < len(text):
        if not word_char(text[index]):
            index += 1
            continue
        start = index
        index += 1
        while index < len(text):
            if word_char(text[index]):
                index += 1
            elif (text[index] in "'’" and index + 1 < len(text)
                  and word_char(text[index - 1]) and word_char(text[index + 1])):
                index += 1
            else:
                break
        result.append({"text": text[start:index].casefold(), "start": start, "end": index})
    return result
''',
    },
    "workflow-transitions": {
        "function": "apply_workflow",
        "description": (
            "Replay events through a finite-state workflow. `transitions` maps "
            "state names to event-name/next-state mappings. Start at `initial`; "
            "for every event emit `{event, state, accepted}` after processing. "
            "Unknown events leave the state unchanged and are marked rejected. "
            "An event value may be a string or a mapping with an `event` field."
        ),
        "starter": '''def apply_workflow(payload):
    state = payload.get("initial")
    return [{"event": event, "state": state, "accepted": True}
            for event in payload.get("events", [])]
''',
        "reference": '''def apply_workflow(payload):
    state = payload.get("initial")
    transitions = payload.get("transitions", {})
    result = []
    for item in payload.get("events", []):
        event = item.get("event") if isinstance(item, dict) else item
        choices = transitions.get(state, {}) if isinstance(transitions, dict) else {}
        accepted = isinstance(choices, dict) and event in choices
        if accepted:
            state = choices[event]
        result.append({"event": event, "state": state, "accepted": accepted})
    return result
''',
    },
    "log-window-aggregation": {
        "function": "aggregate_logs",
        "description": (
            "Aggregate valid log records into fixed epoch-second windows by "
            "service. A record has a nonnegative integer `time`, nonempty string "
            "`service`, and finite numeric `value` (booleans are invalid). "
            "Bucket start is floor(time / window) * window. Return rows sorted by "
            "bucket then service with count, sum, min, and max. Invalid window "
            "returns an empty list."
        ),
        "starter": '''def aggregate_logs(payload):
    rows = payload.get("records", [])
    return [{"service": row.get("service"), "count": 1, "sum": row.get("value")}
            for row in rows]
''',
        "reference": '''def aggregate_logs(payload):
    import math
    window = payload.get("window")
    if type(window) is not int or window <= 0:
        return []
    groups = {}
    for row in payload.get("records", []):
        if not isinstance(row, dict):
            continue
        time, service, value = row.get("time"), row.get("service"), row.get("value")
        if type(time) is not int or time < 0 or not isinstance(service, str) or not service:
            continue
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value)):
            continue
        start = (time // window) * window
        key = (start, service)
        if key not in groups:
            groups[key] = [0, 0, value, value]
        aggregate = groups[key]
        aggregate[0] += 1
        aggregate[1] += value
        aggregate[2] = min(aggregate[2], value)
        aggregate[3] = max(aggregate[3], value)
    return [{"start": start, "service": service, "count": values[0],
             "sum": values[1], "min": values[2], "max": values[3]}
            for (start, service), values in sorted(groups.items())]
''',
    },
    "canonical-path-index": {
        "function": "index_paths",
        "description": (
            "Normalize relative POSIX-style paths by removing empty and `.` "
            "segments and resolving `..` against a preceding normal segment. "
            "Reject absolute paths and paths that escape above the root. Build "
            "a mapping from normalized path to the first record for that path; "
            "ignore malformed rows and preserve record objects unchanged."
        ),
        "starter": '''def index_paths(payload):
    return {row["path"]: row for row in payload.get("records", [])}
''',
        "reference": '''def index_paths(payload):
    result = {}
    for row in payload.get("records", []):
        if not isinstance(row, dict) or not isinstance(row.get("path"), str):
            continue
        path = row["path"]
        if path.startswith("/"):
            continue
        parts = []
        invalid = False
        for part in path.split("/"):
            if part in ("", "."):
                continue
            if part == "..":
                if not parts:
                    invalid = True
                    break
                parts.pop()
            else:
                parts.append(part)
        if invalid or not parts:
            continue
        normalized = "/".join(parts)
        if normalized not in result:
            result[normalized] = row
    return result
''',
    },
    "quota-apportionment": {
        "function": "apportion_quota",
        "description": (
            "Divide a nonnegative integer quota among named recipients in "
            "proportion to positive integer weights using the largest-remainder "
            "method. Give each recipient the floor of its exact share, then assign "
            "remaining units by descending fractional remainder and lexical name. "
            "Ignore invalid weights and return all valid recipients, including "
            "those receiving zero. Invalid quota or no valid recipient returns {}."
        ),
        "starter": '''def apportion_quota(payload):
    return dict(payload.get("weights", {}))
''',
        "reference": '''def apportion_quota(payload):
    quota, weights = payload.get("quota"), payload.get("weights", {})
    if type(quota) is not int or quota < 0 or not isinstance(weights, dict):
        return {}
    valid = {name: weight for name, weight in weights.items()
             if isinstance(name, str) and type(weight) is int and weight > 0}
    if not valid:
        return {}
    total = sum(valid.values())
    shares = {name: quota * weight for name, weight in valid.items()}
    result = {name: share // total for name, share in shares.items()}
    remaining = quota - sum(result.values())
    order = sorted(valid, key=lambda name: (-(shares[name] % total), name))
    for name in order[:remaining]:
        result[name] += 1
    return {name: result[name] for name in sorted(result)}
''',
    },
}


def inputs(recipe: str, index: int, difficulty: str) -> list[dict[str, Any]]:
    """Return public plus private cases; long tasks receive six private cases."""
    seed = index + 1
    cases: dict[str, list[dict[str, Any]]] = {
        "civil-time-offset": [
            {"values": ["2026-04-05T12:30:00+02:00", "2026-04-05T10:30:00Z", "not-a-time"]},
            {"values": ["2024-02-29T23:45:00-03:30", "2024-03-01T03:15:00Z"]},
            {"values": ["2025-01-01T00:15:00+01:00", "2024-12-31T23:15:00Z"]},
            {"values": ["2026-01-01T00:00:00", "2026-13-01T00:00:00Z", "bad"]},
            {"values": ["2026-05-01T08:00:00+05:45", None, 12]},
            {"values": [f"2026-06-{seed:02d}T00:00:00-12:00", "2026-06-01T00:00:00+14:00"]},
            {"values": ["1900-01-01T00:00:00+00:01", "9999-12-31T23:59:59-00:01"]},
        ],
        "weighted-round-robin": [
            {"weights": {"gamma": 1, "beta": 1, "alpha": 5}, "slots": 7},
            {"weights": {"b": 2, "a": 2}, "slots": 5},
            {"weights": {"only": 4, "bad": 0, "negative": -1}, "slots": 3},
            {"weights": {"a": True, "b": 3.5, "c": 2}, "slots": 4},
            {"weights": {"z": 1, "a": 1, "m": 1}, "slots": 9},
            {"weights": {"alpha": 4, "beta": 1, "gamma": 1}, "slots": 4},
            {"weights": {"x": seed, "y": 2}, "slots": 0},
            {"weights": {}, "slots": 4},
        ],
        "config-overlay": [
            {"base": {"db": {"host": "local", "port": 10}, "flags": ["a"], "gone": True},
             "overrides": [{"db": {"port": 20}, "flags": ["b", "c"], "gone": "__DELETE__"}]},
            {"base": {"a": {"x": 1, "y": 2}}, "overrides": [{"a": {"x": "__DELETE__", "z": 3}}]},
            {"base": {"v": 1}, "overrides": [None, {"v": 2}, "bad", {"n": {"x": 1}}]},
            {"base": {"nested": {"keep": [1, 2], "drop": 3}}, "overrides": [{"nested": {"keep": [], "drop": "__DELETE__"}}]},
            {"base": {"key": "old", "nested": {"x": 1}}, "overrides": [{"key": {"new": 2}, "nested": None}]},
            {"base": {"n": {str(seed): seed}}, "overrides": [{"n": {"extra": seed + 1}}]},
            {"base": {}, "overrides": [{"a": "__DELETE__", "b": "__DELETE__"}]},
        ],
        "unicode-token-spans": [
            {"text": "Don't split naïve café; co‑op isn't a token. 'lead a''b"},
            {"text": "Straße STRASSE e\u0301lan Ελληνικά Русский"},
            {"text": "a'b a''b 'lead' tail’"},
            {"text": "१२३ ٣٤ ﬁancé 👩‍💻 ok"},
            {"text": "line\nnext\tword—dash"},
            {"text": "A\u0301B x\u0301y"},
            {"text": ""},
        ],
        "workflow-transitions": [
            {"initial": "draft", "transitions": {"draft": {"submit": "review"}, "review": ["approve"]},
             "events": ["submit", {"event": "approve"}, "submit"]},
            {"initial": "new", "transitions": {"new": {"start": "running"}, "running": {"finish": "done"}},
             "events": [{"event": "start"}, {"event": "unknown"}, "finish"]},
            {"initial": "x", "transitions": {"x": {"go": "y"}, "y": {"go": "z"}}, "events": ["go", "go", "go"]},
            {"initial": "idle", "transitions": {"idle": {"wake": "awake", "reset": "idle"}}, "events": [None, "reset", "wake"]},
            {"initial": "s", "transitions": {}, "events": ["x", "x"]},
            {"initial": "q", "transitions": {"q": {f"step-{seed}": "r"}}, "events": [f"step-{seed}"]},
            {"initial": "a", "transitions": {"a": ["not-a-map"]}, "events": ["not-a-map"]},
        ],
        "log-window-aggregation": [
            {"window": 60, "records": [{"time": 2, "service": "api", "value": 3}, {"time": 59, "service": "api", "value": -1}, {"time": 60, "service": "api", "value": 5}, {"time": 5, "service": "db", "value": 4}, {"time": 8, "service": "api", "value": True}, {"time": -1, "service": "api", "value": 7}]},
            {"window": 10, "records": [{"time": 19, "service": "z", "value": 2.5}, {"time": 10, "service": "a", "value": 1}, {"time": 11, "service": "z", "value": 3}]},
            {"window": 5, "records": [{"time": -1, "service": "x", "value": 1}, {"time": 0, "service": "x", "value": True}, {"time": 1, "service": "x", "value": 2}]},
            {"window": 1, "records": [{"time": 1, "service": "", "value": 2}, None, {"time": 1, "service": "ok", "value": float("inf")}]},
            {"window": 0, "records": [{"time": 0, "service": "x", "value": 1}]},
            {"window": 7, "records": [{"time": seed * 7, "service": "worker", "value": seed}, {"time": seed * 7 + 6, "service": "worker", "value": -seed}]},
            {"window": 3, "records": [{"time": 0, "service": "b", "value": 0}, {"time": 0, "service": "a", "value": 0}, {"time": 3, "service": "a", "value": 0}]},
        ],
        "canonical-path-index": [
            {"records": [{"path": "src/./core.py", "n": 1}, {"path": "src/lib/../core.py", "n": 2}, {"path": "README", "n": 3}, {"path": "/../../escape", "n": 4}, {"path": ".", "n": 5}]},
            {"records": [{"path": "a/b/../../c", "n": 1}, {"path": "c", "n": 2}, {"path": "a//d/", "n": 3}]},
            {"records": [{"path": "../../escape", "n": 1}, {"path": "/absolute", "n": 2}, {"path": "./ok", "n": 3}]},
            {"records": [{"path": "", "n": 1}, {"path": ".", "n": 2}, {"path": "a/..", "n": 3}]},
            {"records": [None, {"path": 7}, {"path": "x", "n": 1}, {"path": "x", "n": 2}]},
            {"records": [{"path": f"dir{seed}/../file", "n": seed}, {"path": "file", "n": 0}]},
            {"records": [{"path": "a/.../b", "n": 1}, {"path": "a/../../b", "n": 2}]},
        ],
        "quota-apportionment": [
            {"quota": 10, "weights": {"c": 1, "a": 1, "b": 1}},
            {"quota": 7, "weights": {"north": 5, "south": 3, "west": 2}},
            {"quota": 0, "weights": {"a": 4, "b": 2}},
            {"quota": 3, "weights": {"b": 1, "a": 1, "bad": 0, "wrong": True}},
            {"quota": -1, "weights": {"a": 1}},
            {"quota": seed, "weights": {"x": seed, "y": 2}},
            {"quota": 2, "weights": {"solo": 9, "none": -1}},
        ],
    }
    if recipe not in cases:
        raise KeyError(f"unknown round2 train recipe: {recipe}")
    private_count = 6 if difficulty == "long" else 3
    return cases[recipe][:1 + private_count]


def _variant(identifier: str, defect: str, source: str, difficulty: str = "medium") -> dict[str, str]:
    return {"id": identifier, "defect": defect, "difficulty": difficulty, "source": source}


# Six intentionally different incomplete implementations for each family.
# The builder pairs each one with the same contract and independent hidden set.
VARIANTS: dict[str, list[dict[str, str]]] = {
    "civil-time-offset": [
        _variant("starter", "appends Z without parsing or conversion", RECIPES["civil-time-offset"]["starter"]),
        _variant("keep-local", "keeps wall clock and discards source offset", '''def normalize_instants(payload):
    return [value[:19] + "Z" if isinstance(value, str) and len(value) >= 19 else None for value in payload.get("values", [])]
'''),
        _variant("hours-only", "adjusts hours but ignores offset minutes and date rollover", '''def normalize_instants(payload):
    out = []
    for value in payload.get("values", []):
        try:
            hour = int(value[11:13]); sign = -1 if value[-6] == "+" else 1
            out.append(value[:11] + f"{(hour + sign * int(value[-5:-3])) % 24:02d}" + value[13:19] + "Z")
        except Exception:
            out.append(None)
    return out
'''),
        _variant("utc-only", "accepts only timestamps already marked Z", '''def normalize_instants(payload):
    return [value[:-1] + "Z" if isinstance(value, str) and value.endswith("Z") else None for value in payload.get("values", [])]
'''),
        _variant("accept-naive", "treats timezone-naive values as UTC", '''def normalize_instants(payload):
    from datetime import datetime, timezone
    out = []
    for value in payload.get("values", []):
        try:
            text = value[:-1] + "+00:00" if value.endswith("Z") else value
            out.append(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        except Exception:
            out.append(None)
    return out
''', "long"),
        _variant("partial-validation", "converts offsets but misses invalid values and range overflow", '''def normalize_instants(payload):
    from datetime import datetime, timezone
    out = []
    for value in payload.get("values", []):
        try:
            text = value[:-1] + "+00:00" if value.endswith("Z") else value
            out.append(datetime.fromisoformat(text).astimezone(timezone.utc).isoformat().replace("+00:00", "Z"))
        except Exception:
            out.append("invalid")
    return out
''', "long"),
    ],
    "weighted-round-robin": [
        _variant("starter", "returns mapping order rather than weighted choices", RECIPES["weighted-round-robin"]["starter"]),
        _variant("repeat-weight", "repeats each name weight times without smooth interleaving", '''def schedule_weighted(payload):
    rows = []
    for name, weight in sorted(payload.get("weights", {}).items()):
        if type(weight) is int and weight > 0:
            rows.extend([name] * weight)
    return rows[:max(0, payload.get("slots", 0))]
'''),
        _variant("static-cycle", "uses fixed sorted cycle and ignores weights", '''def schedule_weighted(payload):
    names = sorted(name for name, weight in payload.get("weights", {}).items() if type(weight) is int and weight > 0)
    return [names[i % len(names)] for i in range(payload.get("slots", 0))] if names else []
''', "long"),
        _variant("no-score-reset", "never subtracts total weight after selecting a worker", '''def schedule_weighted(payload):
    weights = payload.get("weights", {}); current = {k: 0 for k in weights}; out = []
    for _ in range(max(0, payload.get("slots", 0))):
        for k, w in weights.items(): current[k] += w
        winner = max(current, key=current.get); out.append(winner); current[winner] = 0
    return out
'''),
        _variant("bool-weights", "counts booleans as integer weights", '''def schedule_weighted(payload):
    weights = {k: v for k, v in payload.get("weights", {}).items() if isinstance(v, int) and v > 0}
    return [max(weights, key=weights.get)] * max(0, payload.get("slots", 0)) if weights else []
''', "long"),
        _variant("unstable-ties", "breaks equal scores by insertion order and mishandles bad slot types", '''def schedule_weighted(payload):
    w = payload.get("weights", {}); cur = {k: 0 for k in w}; total = sum(v for v in w.values() if type(v) is int and v > 0); out = []
    for _ in range(payload.get("slots", 0)):
        for k, v in w.items():
            if type(v) is int and v > 0: cur[k] += v
        if not cur: break
        k = max(cur, key=cur.get); out.append(k); cur[k] -= total
    return out
''', "long"),
    ],
    "config-overlay": [
        _variant("starter", "performs only a shallow update", RECIPES["config-overlay"]["starter"]),
        _variant("base-only", "ignores every override layer", '''def overlay_config(payload):
    return dict(payload.get("base", {}))
'''),
        _variant("last-layer", "uses only the final override layer", '''def overlay_config(payload):
    result = dict(payload.get("base", {})); layers = payload.get("overrides", [])
    if layers: result.update(layers[-1])
    return result
'''),
        _variant("delete-literal", "stores deletion marker as ordinary data", '''def overlay_config(payload):
    result = dict(payload.get("base", {}))
    for layer in payload.get("overrides", []):
        if isinstance(layer, dict): result.update(layer)
    return result
'''),
        _variant("mutating-recursion", "mutates nested base mappings and recurses incompletely", '''def overlay_config(payload):
    result = payload.get("base", {})
    for layer in payload.get("overrides", []):
        if isinstance(layer, dict):
            for k, v in layer.items():
                if isinstance(v, dict) and isinstance(result.get(k), dict): result[k].update(v)
                else: result[k] = v
    return result
''', "long"),
        _variant("list-merge", "concatenates lists rather than replacing them and fails malformed layers", '''def overlay_config(payload):
    def merge(a, b):
        out = dict(a)
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict): out[k] = merge(out[k], v)
            elif isinstance(v, list) and isinstance(out.get(k), list): out[k] = out[k] + v
            else: out[k] = v
        return out
    out = dict(payload.get("base", {}))
    for layer in payload.get("overrides", []): out = merge(out, layer)
    return out
''', "long"),
    ],
    "unicode-token-spans": [
        _variant("starter", "splits whitespace and reports offsets of tokens in the split list", RECIPES["unicode-token-spans"]["starter"]),
        _variant("ascii-only", "recognizes ASCII alphanumeric runs only", '''def token_spans(payload):
    import re
    text = payload.get("text", "")
    return [{"text": m.group().lower(), "start": m.start(), "end": m.end()} for m in re.finditer(r"[A-Za-z0-9]+", text)]
'''),
        _variant("no-spans", "case-folds whitespace tokens but emits incorrect spans", '''def token_spans(payload):
    return [{"text": w.casefold(), "start": 0, "end": len(w)} for w in payload.get("text", "").split()]
'''),
        _variant("marks-split", "treats combining marks as separators and loses Unicode words", '''def token_spans(payload):
    import unicodedata
    text = payload.get("text", ""); out = []; start = None
    for i, ch in enumerate(text + " "):
        if unicodedata.category(ch)[0] in ("L", "N"):
            if start is None: start = i
        elif start is not None:
            out.append({"text": text[start:i].casefold(), "start": start, "end": i}); start = None
    return out
'''),
        _variant("apostrophes-anywhere", "allows punctuation to join words without checking both neighbors", '''def token_spans(payload):
    import re
    text = payload.get("text", ""); out = []
    for m in re.finditer(r"[\\w'’]+", text, re.UNICODE):
        out.append({"text": m.group().casefold(), "start": m.start(), "end": m.end()})
    return out
''', "long"),
        _variant("offset-after-fold", "computes source offsets after case-folding expands characters", '''def token_spans(payload):
    import re
    text = payload.get("text", "").casefold()
    return [{"text": m.group(), "start": m.start(), "end": m.end()} for m in re.finditer(r"[\\w]+", text)]
''', "long"),
    ],
    "workflow-transitions": [
        _variant("starter", "marks all events accepted without following transitions", RECIPES["workflow-transitions"]["starter"]),
        _variant("ignore-state", "looks up event transitions globally instead of for current state", '''def apply_workflow(payload):
    state = payload.get("initial"); all_transitions = payload.get("transitions", {}); out = []
    for event in payload.get("events", []):
        event = event.get("event") if isinstance(event, dict) else event
        dest = next((m[event] for m in all_transitions.values() if isinstance(m, dict) and event in m), None)
        ok = dest is not None
        if ok: state = dest
        out.append({"event": event, "state": state, "accepted": ok})
    return out
'''),
        _variant("reject-missing", "drops rejected events instead of retaining trace positions", '''def apply_workflow(payload):
    state = payload.get("initial"); out = []
    for event in payload.get("events", []):
        event = event.get("event") if isinstance(event, dict) else event
        choices = payload.get("transitions", {}).get(state, {})
        if event in choices:
            state = choices[event]; out.append({"event": event, "state": state, "accepted": True})
    return out
'''),
        _variant("pre-state", "records state before applying a valid transition", '''def apply_workflow(payload):
    state = payload.get("initial"); out = []; t = payload.get("transitions", {})
    for item in payload.get("events", []):
        event = item.get("event") if isinstance(item, dict) else item; choices = t.get(state, {})
        ok = isinstance(choices, dict) and event in choices
        out.append({"event": event, "state": state, "accepted": ok})
        if ok: state = choices[event]
    return out
'''),
        _variant("mapping-only", "does not accept mapping-shaped event records", '''def apply_workflow(payload):
    state = payload.get("initial"); out = []; t = payload.get("transitions", {})
    for event in payload.get("events", []):
        choices = t.get(state, {}); ok = isinstance(choices, dict) and event in choices
        if ok: state = choices[event]
        out.append({"event": event, "state": state, "accepted": ok})
    return out
''', "long"),
        _variant("nonmapping-state", "assumes every state transition table is a mapping", '''def apply_workflow(payload):
    state = payload.get("initial"); out = []
    for item in payload.get("events", []):
        event = item.get("event") if isinstance(item, dict) else item
        choices = payload.get("transitions", {}).get(state, {}); ok = event in choices
        if ok: state = choices[event]
        out.append({"event": event, "state": state, "accepted": ok})
    return out
''', "long"),
    ],
    "log-window-aggregation": [
        _variant("starter", "returns one partial row per input record", RECIPES["log-window-aggregation"]["starter"]),
        _variant("no-window", "groups by service but ignores fixed windows", '''def aggregate_logs(payload):
    groups = {}
    for row in payload.get("records", []):
        if isinstance(row, dict):
            key = row.get("service"); groups.setdefault(key, []).append(row.get("value", 0))
    return [{"service": k, "count": len(v), "sum": sum(v)} for k, v in groups.items()]
'''),
        _variant("floor-boundary", "uses ceiling-style buckets at exact boundaries", '''def aggregate_logs(payload):
    w = payload.get("window", 1); g = {}
    for r in payload.get("records", []):
        if isinstance(r, dict):
            start = ((r.get("time", 0) + w - 1) // w) * w; k = (start, r.get("service")); g.setdefault(k, []).append(r.get("value", 0))
    return [{"start": k[0], "service": k[1], "count": len(v), "sum": sum(v), "min": min(v), "max": max(v)} for k, v in sorted(g.items())]
'''),
        _variant("arrival-order", "aggregates but preserves insertion order and omits extrema", '''def aggregate_logs(payload):
    w = payload.get("window", 1); g = {}
    for r in payload.get("records", []):
        if isinstance(r, dict):
            k = ((r.get("time", 0) // w) * w, r.get("service")); a = g.setdefault(k, [0, 0]); a[0] += 1; a[1] += r.get("value", 0)
    return [{"start": k[0], "service": k[1], "count": a[0], "sum": a[1]} for k, a in g.items()]
'''),
        _variant("bool-values", "accepts booleans and nonfinite numbers as measurements", '''def aggregate_logs(payload):
    import math
    w = payload.get("window", 1); g = {}
    for r in payload.get("records", []):
        try:
            k = ((r["time"] // w) * w, r["service"]); a = g.setdefault(k, []); a.append(r["value"])
        except Exception: pass
    return [{"start": k[0], "service": k[1], "count": len(v), "sum": sum(v), "min": min(v), "max": max(v)} for k, v in sorted(g.items())]
''', "long"),
        _variant("bad-records", "does not validate window, timestamps, service, or finite values consistently", '''def aggregate_logs(payload):
    w = payload.get("window"); groups = {}
    for r in payload.get("records", []):
        if not isinstance(r, dict): continue
        key = ((r.get("time", 0) // w) * w, r.get("service")); groups.setdefault(key, []).append(r.get("value"))
    return [{"start": k[0], "service": k[1], "count": len(v), "sum": sum(v), "min": min(v), "max": max(v)} for k, v in sorted(groups.items())]
''', "long"),
    ],
    "canonical-path-index": [
        _variant("starter", "uses raw paths and overwrites duplicate records", RECIPES["canonical-path-index"]["starter"]),
        _variant("dot-only", "removes dot segments but does not resolve parent segments", '''def index_paths(payload):
    out = {}
    for row in payload.get("records", []):
        if isinstance(row, dict) and isinstance(row.get("path"), str):
            key = "/".join(p for p in row["path"].split("/") if p not in ("", ".")); out.setdefault(key, row)
    return out
'''),
        _variant("keep-escape", "allows parent segments to escape above the relative root", '''def index_paths(payload):
    out = {}
    for r in payload.get("records", []):
        if isinstance(r, dict) and isinstance(r.get("path"), str):
            p = []
            for x in r["path"].split("/"):
                if x in ("", "."): continue
                if x == "..":
                    if p: p.pop()
                    else: p.append(x)
                else: p.append(x)
            if p: out.setdefault("/".join(p), r)
    return out
'''),
        _variant("absolute-accepted", "indexes absolute paths as relative names", '''def index_paths(payload):
    out = {}
    for r in payload.get("records", []):
        if isinstance(r, dict) and isinstance(r.get("path"), str): out.setdefault(r["path"].replace("./", ""), r)
    return out
'''),
        _variant("last-wins", "normalizes paths but replaces the first record on collision", '''def index_paths(payload):
    out = {}
    for r in payload.get("records", []):
        if not isinstance(r, dict) or not isinstance(r.get("path"), str): continue
        p = []
        for x in r["path"].split("/"):
            if x in ("", "."): continue
            if x == "..":
                if not p: break
                p.pop()
            else: p.append(x)
        else:
            if p: out["/".join(p)] = r
    return out
''', "long"),
        _variant("empty-key", "keeps root-equivalent paths under an empty key", '''def index_paths(payload):
    out = {}
    for r in payload.get("records", []):
        if not isinstance(r, dict) or not isinstance(r.get("path"), str) or r["path"].startswith("/"): continue
        p = []
        for x in r["path"].split("/"):
            if x in ("", "."): continue
            if x == "..":
                if p: p.pop()
                else: break
            else: p.append(x)
        else: out.setdefault("/".join(p), r)
    return out
''', "long"),
    ],
    "quota-apportionment": [
        _variant("starter", "returns weights instead of allocated integer shares", RECIPES["quota-apportionment"]["starter"]),
        _variant("floor-only", "discards leftover quota after flooring exact shares", '''def apportion_quota(payload):
    w = payload.get("weights", {}); q = payload.get("quota", 0); total = sum(v for v in w.values() if type(v) is int and v > 0)
    return {k: q * v // total for k, v in w.items() if isinstance(k, str) and type(v) is int and v > 0} if total else {}
'''),
        _variant("equal-split", "ignores proportional weights and divides evenly", '''def apportion_quota(payload):
    w = payload.get("weights", {}); q = payload.get("quota", 0); names = sorted(k for k, v in w.items() if type(v) is int and v > 0)
    return {k: q // len(names) for k in names} if names else {}
'''),
        _variant("round-each", "rounds each exact share independently and may miss total", '''def apportion_quota(payload):
    w = payload.get("weights", {}); q = payload.get("quota", 0); total = sum(v for v in w.values() if type(v) is int and v > 0)
    return {k: round(q * v / total) for k, v in w.items() if isinstance(k, str) and type(v) is int and v > 0} if total else {}
'''),
        _variant("bool-quota", "accepts boolean quota and boolean weights", '''def apportion_quota(payload):
    q = payload.get("quota"); w = {k: v for k, v in payload.get("weights", {}).items() if isinstance(v, int) and v > 0}
    total = sum(w.values())
    return {k: q * v // total for k, v in w.items()} if isinstance(q, int) and total else {}
''', "long"),
        _variant("unstable-remainder", "assigns largest remainders in mapping order instead of lexical tie-break", '''def apportion_quota(payload):
    q = payload.get("quota"); w = {k: v for k, v in payload.get("weights", {}).items() if isinstance(k, str) and type(v) is int and v > 0}
    if type(q) is not int or q < 0 or not w: return {}
    total = sum(w.values()); out = {k: q*v//total for k,v in w.items()}; left = q-sum(out.values())
    for k in sorted(w, key=lambda k: -(q*w[k] % total))[:left]: out[k] += 1
    return out
''', "long"),
    ],
}

# Builder-facing name and visible-case metadata match the existing held-out
# campaign mutation schema. Keep VARIANTS as a descriptive alias for readers.
MUTATIONS: dict[str, list[dict[str, str]]] = {
    family: [{**variant, "visible_case": "public-0"} for variant in variants]
    for family, variants in VARIANTS.items()
}


def variant_count() -> int:
    """Number of authored faulty-start variants in this module."""
    return sum(len(rows) for rows in MUTATIONS.values())
