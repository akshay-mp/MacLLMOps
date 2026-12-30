"""Calibrate an already-loaded OpenAI-compatible local model server."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import tempfile
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_CONCURRENCY_LEVELS = (1, 2, 4, 8)
DEFAULT_INPUT_BUCKETS = (512, 4096, 16384)
DEFAULT_OUTPUT_PROBES = (32, 64)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fingerprint(profile: dict) -> dict:
    """Exclude endpoint ports, which may be ephemeral, from profile identity."""
    base = profile["base_url"].rstrip("/")
    base = re.sub(r"(?<=://)(?:127\.0\.0\.1|localhost|\[::1\]):\d+", "loopback", base)
    fingerprint = {
        "name": profile["name"],
        "base_url": base,
        "model": profile["model"],
        "context_limit": int(profile["context_limit"]),
        "output_cap": int(profile["output_cap"]),
        "max_slots": int(profile["max_slots"]),
        "runtime": profile.get("runtime", {}),
        "fingerprint": profile.get("fingerprint", {}),
        "slot_options": profile.get("slot_options", {}),
        "concurrency_levels": profile.get("concurrency_levels", DEFAULT_CONCURRENCY_LEVELS),
        "input_buckets": profile.get("input_buckets", DEFAULT_INPUT_BUCKETS),
        "output_probe_tokens": profile.get("output_probe_tokens", DEFAULT_OUTPUT_PROBES),
        "repeats": int(profile.get("repeats", 2)),
        "goodput_targets_ms": profile.get("goodput_targets_ms", {}),
    }
    if profile.get("reasoning_effort") is not None:
        fingerprint["reasoning_effort"] = profile["reasoning_effort"]
    # Keep legacy profile ids unchanged while allowing model-specific tool
    # probe allowances to invalidate only profiles that configure them.
    if profile.get("tool_probe_output_tokens") is not None:
        fingerprint["tool_probe_output_tokens"] = int(
            profile["tool_probe_output_tokens"]
        )
    for optional_key in ("output_probe_tokens_per_integer", "seed"):
        if profile.get(optional_key) is not None:
            fingerprint[optional_key] = profile[optional_key]
    return fingerprint


def _profile_id(fingerprint: dict) -> str:
    data = json.dumps(fingerprint, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _fail_calibration(cache_path: Path, profile_id: str, trials: list[dict], message: str):
    _save_json(
        cache_path.with_suffix(".partial.json"),
        {
            "profile_id": profile_id,
            "created_at": _now(),
            "status": "failed",
            "failure": message,
            "trials": trials,
        },
    )
    raise RuntimeError(message)


def _resource_sample() -> dict:
    sample = {
        "platform": platform.platform(),
        "swap_used_mb": None,
        "memory_pressure_level": None,
        "memory_pressure_summary": None,
    }
    if platform.system() != "Darwin":
        return sample
    try:
        output = subprocess.run(
            ["sysctl", "vm.swapusage"], check=True, capture_output=True,
            text=True, timeout=3,
        ).stdout
        match = re.search(r"used\s*=\s*([0-9.]+)M", output)
        if match:
            sample["swap_used_mb"] = float(match.group(1))
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        output = subprocess.run(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
            check=True, capture_output=True, text=True, timeout=3,
        ).stdout.strip()
        sample["memory_pressure_level"] = int(output)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    try:
        output = subprocess.run(
            ["memory_pressure", "-Q"], check=True, capture_output=True,
            text=True, timeout=3,
        ).stdout.strip()
        sample["memory_pressure_summary"] = output or None
    except (OSError, subprocess.SubprocessError):
        pass
    return sample


def _resource_guard(start: dict, current: dict, profile: dict) -> tuple[bool, str | None]:
    max_swap_delta = float(profile.get("max_swap_delta_mb", 512))
    start_swap, current_swap = start.get("swap_used_mb"), current.get("swap_used_mb")
    if start_swap is not None and current_swap is not None:
        if current_swap - start_swap > max_swap_delta:
            return False, "swap_growth_limit"
    level = current.get("memory_pressure_level")
    if isinstance(level, int) and level >= int(profile.get("max_memory_pressure_level", 2)):
        return False, "memory_pressure_limit"
    return True, None


def _context_prompt(target_tokens: int, marker: str) -> str:
    """Place three unique anchors at separated positions in an approximate-size prompt."""
    target_chars = max(160, target_tokens * 4)
    chunk = (
        "The implementation note describes a Python module, public interfaces, "
        "bounded input handling, regression tests, and a reliable local check. "
    )
    filler = (chunk * math.ceil(target_chars / len(chunk)))[:target_chars]
    head, centre, tail = f"HEAD_{marker}", f"MID_{marker}", f"TAIL_{marker}"
    one_third = len(filler) // 3
    two_thirds = 2 * one_third
    prompt = (
        "Find the three unique labels embedded in the long note below. "
        "Return each label exactly as written, in document order, separated "
        "by spaces. Do not repeat labels from this instruction.\n"
        f"{head}\n{filler[:one_third]}\n{centre}\n"
        f"{filler[one_third:two_thirds]}\n{tail}\n{filler[two_thirds:]}"
    )
    return prompt


def _sequence_probe(
    target_tokens: int, marker: str, tokens_per_integer: int = 5
) -> tuple[str, int]:
    # Numeric tokens vary in size. Profiles can use a conservative divisor
    # when model-side reasoning shares the completion allowance with content.
    count = max(1, target_tokens // max(1, int(tokens_per_integer)))
    head, tail = f"H{marker}", f"T{marker}"
    groups = [range(start, min(start + 8, count)) for start in range(0, count, 8)]
    sequence = " ; ".join(" ".join(map(str, group)) for group in groups)
    return f"Return exactly {head} {sequence} {tail}.", count


def _run_output_probe(profile: dict, requested: int, timeout: float) -> dict:
    # Stable marker length keeps tokenization comparable across cache probes.
    marker = f"O{requested}_ZXQ"
    tokens_per_integer = int(profile.get("output_probe_tokens_per_integer", 5))
    prompt, number_count = _sequence_probe(
        requested, marker, tokens_per_integer=tokens_per_integer
    )
    result = _stream_request(
        profile, prompt=prompt, marker=marker,
        max_tokens=requested, timeout=timeout,
    )
    content = result["content"]
    head, tail = f"H{marker}", f"T{marker}"
    groups = [
        range(start, min(start + 8, number_count))
        for start in range(0, number_count, 8)
    ]
    sequence = " ; ".join(" ".join(map(str, group)) for group in groups)
    result["integrity_ok"] = (
        result["error"] is None
        and result["finish_reason"] == "stop"
        and head in content and tail in content and sequence in content
    )
    result["requested_output_cap_tokens"] = requested
    result["verified_generated_tokens"] = (
        result["completion_tokens"] if result["integrity_ok"] else None
    )
    return result


def _tool_probe_prompt(marker: str) -> str:
    return f"Call record_result with marker set to {marker}. Do not explain."


def _stream_request(
    profile: dict,
    *,
    prompt: str,
    marker: str,
    max_tokens: int,
    barrier: threading.Barrier | None = None,
    tool_probe: bool = False,
    timeout: float = 90,
) -> dict:
    if barrier is not None:
        barrier.wait(timeout=timeout)
    url = f"{profile['base_url'].rstrip('/')}/chat/completions"
    body = {
        "model": profile["model"],
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if profile.get("reasoning_effort") is not None:
        body["reasoning_effort"] = profile["reasoning_effort"]
    if profile.get("seed") is not None:
        body["seed"] = int(profile["seed"])
    if tool_probe:
        body["tools"] = [{
            "type": "function",
            "function": {
                "name": "record_result",
                "description": "Record the calibration marker.",
                "parameters": {
                    "type": "object",
                    "properties": {"marker": {"type": "string"}},
                    "required": ["marker"],
                    "additionalProperties": False,
                },
            },
        }]
        # `auto` works with servers which do not implement forced function choice.
        body["tool_choice"] = "auto"
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if profile.get("api_key"):
        headers["Authorization"] = f"Bearer {profile['api_key']}"
    request = Request(url, data=json.dumps(body).encode(), headers=headers)
    started = time.monotonic()
    first_output = None
    first_content = None
    stream_events = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    raw_sse_events: list[dict] = []
    tool_calls: dict[int, dict[str, str]] = {}
    usage = None
    finish_reason = None
    error = None
    try:
        with urlopen(request, timeout=timeout) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                raw_sse_events.append(event)
                choices = event.get("choices") or []
                if choices:
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    reasoning = delta.get("reasoning_content")
                    if isinstance(reasoning, str) and reasoning:
                        if first_output is None:
                            first_output = time.monotonic()
                        reasoning_parts.append(reasoning)
                        stream_events += 1
                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        if first_output is None:
                            first_output = time.monotonic()
                        if first_content is None:
                            first_content = time.monotonic()
                        content_parts.append(text)
                        stream_events += 1
                    for call in delta.get("tool_calls") or []:
                        current = tool_calls.setdefault(
                            call.get("index", 0), {"name": "", "arguments": ""}
                        )
                        function = call.get("function") or {}
                        name = function.get("name") or ""
                        arguments = function.get("arguments") or ""
                        if name or arguments:
                            if first_output is None:
                                first_output = time.monotonic()
                            if first_content is None:
                                first_content = time.monotonic()
                            stream_events += 1
                            current["name"] += name
                            current["arguments"] += arguments
                    finish_reason = choice.get("finish_reason") or finish_reason
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]
    except (OSError, HTTPError, URLError, TimeoutError, ValueError) as exc:
        error = str(exc)
    ended = time.monotonic()
    parsed_calls = []
    for call in tool_calls.values():
        try:
            arguments = json.loads(call["arguments"])
        except json.JSONDecodeError:
            arguments = None
        parsed_calls.append({"name": call["name"], "arguments": arguments})
    completion_tokens = usage.get("completion_tokens") if usage else None
    prompt_tokens = usage.get("prompt_tokens") if usage else None
    ttft = first_output - started if first_output is not None else None
    elapsed = ended - started
    decode_seconds = max(ended - first_output, 0) if first_output is not None else None
    tpot = None
    decode_tps = None
    if isinstance(completion_tokens, int) and completion_tokens > 1 and decode_seconds:
        tpot = decode_seconds / (completion_tokens - 1)
        decode_tps = (completion_tokens - 1) / decode_seconds
    return {
        "marker": marker,
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": parsed_calls,
        "raw_sse_events": raw_sse_events,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "request_started_monotonic": started,
        "first_output_monotonic": first_output,
        "first_content_monotonic": first_content,
        "request_ended_monotonic": ended,
        "ttft_seconds": ttft,
        "end_to_end_seconds": elapsed,
        "tpot_seconds": tpot,
        "decode_tokens_per_second": decode_tps,
        "stream_events": stream_events,
        "error": error,
    }


def _content_ok(result: dict, marker: str) -> bool:
    content = result["content"]
    anchors = [f"HEAD_{marker}", f"MID_{marker}", f"TAIL_{marker}"]
    positions = [content.find(anchor) for anchor in anchors]
    return (
        result["error"] is None
        and result["finish_reason"] == "stop"
        and all(position >= 0 for position in positions)
        and positions == sorted(positions)
    )


def _tool_ok(result: dict, marker: str) -> bool:
    return (
        result["error"] is None
        and result["finish_reason"] in {"tool_calls", "stop"}
        and any(
            call["name"] == "record_result"
            and call["arguments"] == {"marker": marker}
            for call in result["tool_calls"]
        )
    )


def _parallel_batch(
    profile: dict,
    *,
    concurrency: int,
    input_tokens: int,
    output_cap: int,
    repetition: int,
    timeout: float,
) -> dict:
    barrier = threading.Barrier(concurrency)
    marker_prefix = f"CAL_{concurrency}_{input_tokens}_{repetition}"
    cohort_start = time.monotonic()

    def one(index: int) -> dict:
        marker = f"{marker_prefix}_{index}"
        return _stream_request(
            profile,
            prompt=_context_prompt(input_tokens, marker),
            marker=marker,
            max_tokens=output_cap,
            barrier=barrier,
            timeout=timeout,
        )

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(one, index) for index in range(concurrency)]
        results = [future.result(timeout=timeout + 10) for future in futures]
    cohort_end = time.monotonic()
    for result in results:
        result["integrity_ok"] = _content_ok(result, result["marker"])
    # Verify a full intersection, not merely that some two requests overlapped.
    spans = [
        (result["first_output_monotonic"], 1)
        for result in results
        if result["integrity_ok"] and result["first_output_monotonic"] is not None
    ] + [
        (result["request_ended_monotonic"], -1)
        for result in results if result["integrity_ok"]
    ]
    # End markers precede starts at the same timestamp, preserving half-open spans.
    spans.sort(key=lambda item: (item[0], item[1]))
    active = peak = 0
    for _, delta in spans:
        active += delta
        peak = max(peak, active)
    complete = [result for result in results if result["integrity_ok"]]
    tokens = [result["completion_tokens"] for result in complete]
    known_tokens = [value for value in tokens if isinstance(value, int)]
    duration = cohort_end - cohort_start
    return {
        "concurrency": concurrency,
        "input_target_tokens_approx": input_tokens,
        "output_cap_tokens": output_cap,
        "repetition": repetition,
        "offered": concurrency,
        "completed": len(complete),
        "failed": concurrency - len(complete),
        "peak_overlapping_streams": peak,
        "overlap_verified": concurrency == 1 or peak == concurrency,
        "cohort_seconds": duration,
        "aggregate_output_tokens_per_second": (
            sum(known_tokens) / duration if known_tokens and duration else None
        ),
        "token_usage_available": len(known_tokens) == concurrency,
        "requests": results,
    }


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _serial_targets(samples: list[dict], overrides: dict) -> dict:
    good = [sample for sample in samples if sample["integrity_ok"]]
    medians = {
        "ttft": _median([sample["ttft_seconds"] for sample in good if sample["ttft_seconds"] is not None]),
        "tpot": _median([sample["tpot_seconds"] for sample in good if sample["tpot_seconds"] is not None]),
        "e2e": _median([sample["end_to_end_seconds"] for sample in good if sample["end_to_end_seconds"] is not None]),
    }
    # Default limits are twice the matched warmed one-worker median.
    targets = {key: value * 2 if value is not None else None for key, value in medians.items()}
    for key, value in overrides.items():
        if key in targets and value is not None and float(value) > 0:
            targets[key] = float(value) / 1000
    return medians, targets


def _summarize_batch(batch: dict, targets: dict) -> dict:
    requests = batch["requests"]
    complete = [item for item in requests if item["integrity_ok"]]

    def qualifies(item: dict) -> bool:
        metrics = {
            "ttft": item["ttft_seconds"],
            "tpot": item["tpot_seconds"],
            "e2e": item["end_to_end_seconds"],
        }
        return all(
            targets[key] is not None
            and metrics[key] is not None
            and metrics[key] <= targets[key]
            for key in metrics
        )

    qualified = [item for item in complete if qualifies(item)]
    duration = batch["cohort_seconds"]
    known_tokens = [
        item["completion_tokens"] for item in qualified
        if isinstance(item["completion_tokens"], int)
    ]
    return {
        **{key: batch[key] for key in (
            "concurrency", "input_target_tokens_approx", "output_cap_tokens",
            "repetition", "offered", "completed", "failed",
            "peak_overlapping_streams", "overlap_verified", "cohort_seconds",
            "aggregate_output_tokens_per_second", "token_usage_available",
        )},
        "qualified_requests": len(qualified),
        "qualified_requests_per_minute": len(qualified) * 60 / duration if duration else 0,
        "qualified_output_tokens_per_second": (
            sum(known_tokens) / duration if known_tokens and duration else None
        ),
        "median_ttft_seconds": _median([item["ttft_seconds"] for item in complete if item["ttft_seconds"] is not None]),
        "median_tpot_seconds": _median([item["tpot_seconds"] for item in complete if item["tpot_seconds"] is not None]),
        "median_end_to_end_seconds": _median([item["end_to_end_seconds"] for item in complete if item["end_to_end_seconds"] is not None]),
        "goodput_targets_ms": {key: value * 1000 if value is not None else None for key, value in targets.items()},
        "request_results": requests,
    }


def _probe_tool(profile: dict, marker: str, timeout: float, barrier=None) -> dict:
    requested_cap = int(profile.get("tool_probe_output_tokens", 64))
    output_cap = min(requested_cap, int(profile["output_cap"]))
    return _stream_request(
        profile, prompt=_tool_prompt(marker), marker=marker,
        max_tokens=output_cap,
        timeout=timeout, barrier=barrier, tool_probe=True,
    )


def _tool_prompt(marker: str) -> str:
    return f"Call record_result exactly once with marker={marker}. No explanation."


def _budget_probe(profile: dict, concurrency: int, target: int, output_cap: int,
                  repetition: int, timeout: float) -> dict:
    barrier = threading.Barrier(concurrency)

    def one(index: int) -> dict:
        marker = f"BUDGET_{concurrency}_{target}_{repetition}_{index}"
        result = _stream_request(
            profile, prompt=_context_prompt(target, marker), marker=marker,
            max_tokens=output_cap, barrier=barrier, timeout=timeout,
        )
        result["integrity_ok"] = _content_ok(result, marker)
        return result

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(one, index) for index in range(concurrency)]
        return [future.result(timeout=timeout + 10) for future in futures]


def _cached_probe(
    profile: dict,
    concurrency: int,
    timeout: float,
    input_budget: int | None = None,
    output_budget: int | None = None,
) -> list[dict]:
    barrier = threading.Barrier(concurrency)
    def one(index: int) -> dict:
        marker = f"CACHE_{index}_{time.time_ns()}"
        result = _probe_tool(profile, marker, timeout, barrier)
        prompt_tokens = result.get("prompt_tokens")
        completion_tokens = result.get("completion_tokens")
        result["within_cached_budget"] = (
            isinstance(prompt_tokens, int)
            and isinstance(completion_tokens, int)
            and (input_budget is None or prompt_tokens <= input_budget)
            and (output_budget is None or completion_tokens <= output_budget)
            and prompt_tokens + completion_tokens <= int(profile["context_limit"])
        )
        return result
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(one, index) for index in range(concurrency)]
        return [future.result(timeout=timeout + 10) for future in futures]


def _tool_successes(results: list[dict]) -> bool:
    return all(_tool_ok(result, result["marker"]) for result in results)


def _stream_overlap_verified(results: list[dict], predicate) -> bool:
    spans = [
        (result.get("first_output_monotonic"), 1)
        for result in results
        if predicate(result)
        and isinstance(result.get("first_output_monotonic"), (int, float))
    ] + [
        (result.get("request_ended_monotonic"), -1)
        for result in results
        if predicate(result)
        and isinstance(result.get("request_ended_monotonic"), (int, float))
    ]
    spans.sort(key=lambda item: (item[0], item[1]))
    active = peak = 0
    for _, delta in spans:
        active += delta
        peak = max(peak, active)
    return len(results) == 1 or peak == len(results)


def _tool_overlap_verified(results: list[dict]) -> bool:
    return _stream_overlap_verified(
        results, lambda item: _tool_ok(item, item.get("marker", ""))
    )


def calibrate(profile: dict, state_dir: Path, refresh: bool = False) -> dict:
    """Validate/rebuild a profile for an already-loaded local model server.

    Required fields: name, base_url (ending /v1), model, context_limit,
    output_cap, and max_slots. Optional: runtime, fingerprint, slot_options,
    concurrency_levels, input_buckets, output_probe_tokens, repeats,
    request_timeout, goodput_targets_ms, tool_probe_output_tokens,
    output_probe_tokens_per_integer, seed, and resource guard limits.
    """
    required = ("name", "base_url", "model", "context_limit", "output_cap", "max_slots")
    missing = [key for key in required if key not in profile]
    if missing:
        raise ValueError(f"missing calibration profile fields: {', '.join(missing)}")
    if not profile["base_url"].rstrip("/").endswith("/v1"):
        raise ValueError("base_url must end in /v1")
    for key in ("context_limit", "output_cap", "max_slots"):
        if int(profile[key]) < 1:
            raise ValueError(f"{key} must be positive")
    if profile.get("tool_probe_output_tokens") is not None:
        if int(profile["tool_probe_output_tokens"]) < 1:
            raise ValueError("tool_probe_output_tokens must be positive")
    if profile.get("output_probe_tokens_per_integer") is not None:
        if int(profile["output_probe_tokens_per_integer"]) < 1:
            raise ValueError("output_probe_tokens_per_integer must be positive")
    if profile.get("seed") is not None:
        seed = profile["seed"]
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")

    fingerprint = _fingerprint(profile)
    profile_id = _profile_id(fingerprint)
    cache_path = Path(state_dir) / "profiles" / f"{profile_id}.json"
    timeout = float(profile.get("request_timeout", 90))
    cache_invalidation_reason = None
    if refresh and cache_path.is_file():
        cache_invalidation_reason = "explicit_refresh_requested"

    if cache_path.is_file() and not refresh:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            chosen = int(cached["recommended_concurrency"])
            if (
                cached.get("profile_id") != profile_id
                or chosen < 1
                or chosen > int(profile["max_slots"])
                or cached.get("max_verified_input_tokens") is None
                or cached.get("max_verified_output_probe_tokens") is None
                or (
                    chosen not in cached.get("stable_concurrency", [])
                    and not (chosen == 1 and cached.get("selection_fallback"))
                )
            ):
                raise ValueError("cached calibration evidence is incomplete or stale")
            measured_inputs = cached.get("measured_input_budgets")
            if not isinstance(measured_inputs, dict) or not measured_inputs:
                raise ValueError("cached input class evidence is missing")
            if any(
                not isinstance(item, dict)
                or item.get("concurrency") != chosen
                for item in measured_inputs.values()
            ):
                raise ValueError("cached input class concurrency is stale")
            passing_budgets = [
                item["verified_input_tokens"] for item in measured_inputs.values()
                if item.get("passed") and isinstance(item.get("verified_input_tokens"), int)
            ]
            if not passing_budgets:
                raise ValueError("cached calibration has no verified input budget")
            verified_input = max(passing_budgets)
            if cached.get("input_budget_tokens") != verified_input:
                raise ValueError("cached input budget does not match its measurements")
            output_measurements = cached.get("measured_output_probes")
            if not isinstance(output_measurements, dict):
                raise ValueError("cached output probe evidence is missing")
            successful_caps = [
                (int(cap), item)
                for cap, item in output_measurements.items()
                if isinstance(item, dict) and item.get("passed")
            ]
            if not successful_caps:
                raise ValueError("cached calibration has no verified output probe")
            refreshed_outputs = []
            invalidated_output_probes = []
            output_probe_details = []
            for cap, _prior in successful_caps:
                probe = _run_output_probe(profile, cap, timeout)
                output_probe_details.append({
                    "requested_cap_tokens": cap,
                    "prior_actual_tokens": _prior.get("reported_completion_tokens"),
                    "fresh_actual_tokens": probe.get("completion_tokens"),
                    "passed": bool(probe.get("integrity_ok"))
                        and isinstance(probe.get("completion_tokens"), int)
                        and probe["completion_tokens"] > 0,
                })
                if (
                    not probe["integrity_ok"]
                    or not isinstance(probe.get("completion_tokens"), int)
                    or probe["completion_tokens"] <= 0
                ):
                    invalidated_output_probes.append(cap)
                    continue
                refreshed_outputs.append((cap, probe))
            if not refreshed_outputs:
                raise ValueError("cached output probes no longer demonstrate complete output")
            if cached.get("verified_output_budget") != cached.get("output_budget_tokens"):
                raise ValueError("cached output budget fields disagree")
            prior_output_budget = cached.get("output_budget_tokens")
            if not isinstance(prior_output_budget, int) or prior_output_budget <= 0:
                raise ValueError("cached output budget is missing")
            fresh_output_ceiling = max(
                probe["completion_tokens"] for _, probe in refreshed_outputs
            )
            verified_output = min(prior_output_budget, fresh_output_ceiling)
            refreshed_inputs = []
            effective_input_budgets = {}
            for target, item in measured_inputs.items():
                if not item.get("passed"):
                    continue
                output_reserve = int(item["output_reserve_tokens"])
                budget_checks = _budget_probe(
                    profile, chosen, int(target), output_reserve, 0, timeout
                )
                okay = (
                    len(budget_checks) == chosen
                    and all(
                        probe.get("integrity_ok")
                        and isinstance(probe.get("prompt_tokens"), int)
                        and probe["prompt_tokens"] + output_reserve
                            <= int(profile["context_limit"])
                        for probe in budget_checks
                    )
                )
                if not okay or chosen > 1 and not _stream_overlap_verified(
                    budget_checks, lambda probe: probe.get("integrity_ok", False)
                ):
                    raise ValueError("cached input budget did not pass its live probe")
                fresh_input_ceiling = min(
                    probe["prompt_tokens"] for probe in budget_checks
                )
                prior_input_ceiling = int(item["verified_input_tokens"])
                effective_input = min(prior_input_ceiling, fresh_input_ceiling)
                item["verified_input_tokens"] = effective_input
                item["measured_prompt_tokens"] = [
                    probe["prompt_tokens"] for probe in budget_checks
                ]
                effective_input_budgets[str(target)] = effective_input
                refreshed_inputs.append({
                    "input_class_tokens": int(target),
                    "concurrency": chosen,
                    "requests": len(budget_checks),
                    "success": True,
                    "prior_verified_input_tokens": prior_input_ceiling,
                    "fresh_verified_input_tokens": fresh_input_ceiling,
                    "effective_verified_input_tokens": effective_input,
                })
            if not refreshed_inputs:
                raise ValueError("cached calibration has no passing input class")
            verified_input = max(effective_input_budgets.values())
            checks = _cached_probe(
                profile, chosen, timeout, verified_input,
                verified_output,
            )
            if (
                _tool_successes(checks)
                and all(item.get("within_cached_budget") for item in checks)
                and _tool_overlap_verified(checks)
            ):
                cached["cache_status"] = "validated_reused"
                # Loopback ports are intentionally excluded from the
                # fingerprint because the owned server may select a new port.
                cached["base_url"] = profile["base_url"].rstrip("/")
                cached["validation_probe"] = {
                    "success": True,
                    "concurrency": chosen,
                    "requests": len(checks) + len(refreshed_outputs)
                        + sum(item["requests"] for item in refreshed_inputs),
                    "tool_requests": len(checks),
                    "output_probes": len(refreshed_outputs),
                    "invalidated_output_probes": invalidated_output_probes,
                    "input_class_requests": sum(
                        item["requests"] for item in refreshed_inputs
                    ),
                    "all_tool_arguments_valid": True,
                    "within_cached_budgets": True,
                    "verified_output_budget": verified_output,
                    "fresh_output_ceiling": fresh_output_ceiling,
                    "output_probe_details": output_probe_details,
                    "input_classes": refreshed_inputs,
                }
                cached["verified_output_budget"] = verified_output
                cached["output_budget_tokens"] = verified_output
                cached["max_verified_output_probe_tokens"] = verified_output
                cached["max_verified_input_tokens"] = verified_input
                cached["input_budget_tokens"] = verified_input
                for cap, probe in refreshed_outputs:
                    cached["measured_output_probes"][str(cap)][
                        "reported_completion_tokens"
                    ] = probe["completion_tokens"]
                return cached
            raise ValueError("cached tool probe did not pass within refreshed budgets")
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, TimeoutError) as error:
            cache_invalidation_reason = str(error)

    levels = sorted({
        int(value) for value in profile.get("concurrency_levels", DEFAULT_CONCURRENCY_LEVELS)
        if 1 <= int(value) <= int(profile["max_slots"])
    })
    if not levels or levels[0] != 1:
        levels.insert(0, 1)
    buckets = sorted({
        int(value) for value in profile.get("input_buckets", DEFAULT_INPUT_BUCKETS)
        if 1 <= int(value) < int(profile["context_limit"])
    }) or [min(512, int(profile["context_limit"]) - 1)]
    output_caps = sorted({
        int(value) for value in profile.get("output_probe_tokens", DEFAULT_OUTPUT_PROBES)
        if 1 <= int(value) <= int(profile["output_cap"])
    }) or [min(32, int(profile["output_cap"]))]
    repeats = max(1, int(profile.get("repeats", 2)))
    trials: list[dict] = []
    if cache_invalidation_reason:
        trials.append({
            "phase": "cache_validation",
            "status": "invalidated",
            "reason": cache_invalidation_reason,
        })
    resources_start = _resource_sample()

    # Validate requested output sizes with head/tail and complete sequence markers.
    output_results = []
    verified_output_tokens = None
    for requested in output_caps:
        result = _run_output_probe(profile, requested, timeout)
        output_results.append(result)
        if result["integrity_ok"] and isinstance(result["completion_tokens"], int):
            verified_output_tokens = max(verified_output_tokens or 0, result["completion_tokens"])
        trials.append({"phase": "output_probe", **result})
    if not any(item["integrity_ok"] for item in output_results):
        _fail_calibration(
            cache_path, profile_id, trials,
            "calibration failed: no complete output probe passed",
        )

    tool_marker = f"TOOL_{time.time_ns()}"
    tool_result = _probe_tool(profile, tool_marker, timeout)
    tool_ok = _tool_ok(tool_result, tool_marker)
    trials.append({"phase": "tool_probe", **tool_result, "integrity_ok": tool_ok})
    if not tool_ok:
        _fail_calibration(
            cache_path, profile_id, trials,
            "calibration failed: tool probe did not return valid arguments",
        )

    # Run each context budget at concurrency one first, establishing matched
    # latency baselines and actual server-reported prompt token counts.
    serial_samples: dict[int, list[dict]] = {}
    for target in buckets:
        warm_batch = _parallel_batch(
            profile, concurrency=1, input_tokens=target,
            output_cap=min(output_caps[-1], int(profile["output_cap"])),
            repetition=-1, timeout=timeout,
        )
        if not all(
            item["integrity_ok"] and isinstance(item["prompt_tokens"], int)
            for item in warm_batch["requests"]
        ):
            _fail_calibration(
                cache_path, profile_id, trials,
                f"calibration warmup failed for input class {target}",
            )
        trials.append({"phase": "serial_warmup", "input_class_tokens": target,
                       **warm_batch})
        samples = []
        for repetition in range(repeats):
            batch = _parallel_batch(
                profile, concurrency=1, input_tokens=target,
                output_cap=min(output_caps[-1], int(profile["output_cap"])),
                repetition=repetition, timeout=timeout,
            )
            samples.extend(batch["requests"])
            trials.append({"phase": "serial_baseline", **batch})
        serial_samples[target] = samples

    valid_buckets = [
        target for target, samples in serial_samples.items()
        if all(sample["integrity_ok"] for sample in samples)
        and all(isinstance(sample["prompt_tokens"], int) for sample in samples)
    ]
    if not valid_buckets:
        _fail_calibration(
            cache_path, profile_id, trials,
            "calibration failed: no serial input bucket passed with token usage",
        )
    class_targets: dict[int, dict] = {}
    serial_class_medians: dict[str, dict] = {}
    for target in valid_buckets:
        medians, limits = _serial_targets(
            serial_samples[target], profile.get("goodput_targets_ms", {})
        )
        if any(value is None for value in medians.values()):
            _fail_calibration(
                cache_path, profile_id, trials,
                f"calibration failed: serial latency is unavailable for input class {target}",
            )
        class_targets[target] = limits
        serial_class_medians[str(target)] = medians

    # Offer each level and refine the interval around the first failed level.
    passing_levels: dict[int, list[dict]] = {}
    attempted_levels: list[int] = []
    levels_to_test = list(levels)
    index = 0
    stop_reason = None
    while index < len(levels_to_test):
        concurrency = levels_to_test[index]
        attempted_levels.append(concurrency)
        summaries = []
        level_resources_ok = True
        for target in valid_buckets:
            for repetition in range(repeats):
                before = _resource_sample()
                batch = _parallel_batch(
                    profile, concurrency=concurrency,
                    input_tokens=target,
                    output_cap=min(output_caps[-1], int(profile["output_cap"])),
                    repetition=repetition, timeout=timeout,
                )
                after = _resource_sample()
                resource_ok, reason = _resource_guard(resources_start, after, profile)
                level_resources_ok &= resource_ok
                summary = _summarize_batch(batch, class_targets[target])
                summary["input_class_tokens"] = target
                summary["resources_start"] = before
                summary["resources_end"] = after
                summary["resource_guard_passed"] = resource_ok
                summary["resource_guard_reason"] = reason
                summaries.append(summary)
                trials.append({"phase": "concurrency", **summary})

        level_passed = (
            level_resources_ok
            and all(item["completed"] == concurrency for item in summaries)
            and all(item["overlap_verified"] for item in summaries)
            and all(item["token_usage_available"] for item in summaries)
        )
        if level_passed:
            passing_levels[concurrency] = summaries
            index += 1
            continue

        stop_reason = "resource_guard" if not level_resources_ok else "request_or_overlap_failure"
        lower = max(passing_levels, default=0)
        upper = concurrency
        # Test midpoint(s) between the last passing and first failing offer.
        while upper - lower > 1:
            midpoint = (upper + lower) // 2
            if midpoint in attempted_levels:
                break
            levels_to_test.append(midpoint)
            levels_to_test.sort()
            index = levels_to_test.index(midpoint)
            break
        else:
            break

    if 1 not in passing_levels:
        _fail_calibration(
            cache_path, profile_id, trials,
            "calibration failed: one-worker baseline did not pass",
        )

    # Apply per-request SLO targets derived from the matched one-worker run.
    for concurrency, summaries in passing_levels.items():
        # Stability requires every request to meet the three derived latency SLOs.
        for summary in summaries:
            summary["stable_goodput_passed"] = (
                summary["qualified_requests"] == concurrency
                and summary["resource_guard_passed"]
            )

    scored = []
    stable_goodput_widths = []
    for concurrency, summaries in passing_levels.items():
        by_class = {
            target: [item for item in summaries if item["input_class_tokens"] == target]
            for target in valid_buckets
        }
        stable = all(
            len(items) == repeats
            and all(item["stable_goodput_passed"] for item in items)
            for items in by_class.values()
        )
        if stable:
            stable_goodput_widths.append(concurrency)
            # The slowest input class determines the stable request rate.
            goodput = min(
                statistics.median(item["qualified_requests_per_minute"] for item in items)
                for items in by_class.values()
            )
            scored.append((concurrency, goodput))
    best_goodput = max((value for _, value in scored), default=0.0)
    eligible = [
        concurrency for concurrency, value in scored
        if value >= best_goodput * 0.90
    ]
    # If the lowest stable offered level has no target met (e.g. a custom SLO),
    # preserve serial operation and surface zero qualifying goodput.
    recommended = min(eligible) if eligible else 1
    maximum_verified = max(passing_levels)

    # Measure requested input buckets again at the selected concurrency, with
    # a real barrier so each result reflects that concurrency configuration.
    measured_inputs: dict[str, dict] = {}
    for target in buckets:
        repetitions = []
        for repetition in range(repeats):
            before = _resource_sample()
            checks = _budget_probe(
                profile, recommended, target,
                min(output_caps[-1], int(profile["output_cap"])),
                repetition, timeout,
            )
            after = _resource_sample()
            resource_ok, reason = _resource_guard(resources_start, after, profile)
            pass_all = (
                resource_ok and len(checks) == recommended
                and all(item["integrity_ok"] and isinstance(item["prompt_tokens"], int)
                        for item in checks)
                and all(item["prompt_tokens"] + min(output_caps[-1], int(profile["output_cap"]))
                        <= int(profile["context_limit"]) for item in checks)
            )
            repetitions.append({
                "passed": pass_all,
                "requests": checks,
                "resources_start": before,
                "resources_end": after,
                "resource_guard_reason": reason,
            })
            trials.append({"phase": "input_budget", "concurrency": recommended,
                           "input_target_tokens_approx": target, **repetitions[-1]})
        measured_counts = [
            item["prompt_tokens"]
            for repetition in repetitions for item in repetition["requests"]
            if isinstance(item["prompt_tokens"], int)
        ]
        all_passed = len(repetitions) == repeats and all(item["passed"] for item in repetitions)
        measured_inputs[str(target)] = {
            "requested_input_tokens_approx": target,
            "concurrency": recommended,
            "repetitions": repeats,
            "passed": all_passed,
            "measured_prompt_tokens": measured_counts,
            "verified_input_tokens": min(measured_counts) if all_passed and measured_counts else None,
            "output_reserve_tokens": min(output_caps[-1], int(profile["output_cap"])),
        }

    passing_input_sizes = [
        value["verified_input_tokens"] for value in measured_inputs.values()
        if value["passed"] and value["verified_input_tokens"] is not None
    ]
    enforced_input_budget = max(passing_input_sizes) if passing_input_sizes else None
    resources_end = _resource_sample()
    overall_resource_ok, overall_resource_reason = _resource_guard(
        resources_start, resources_end, profile
    )
    swap_start, swap_end = resources_start.get("swap_used_mb"), resources_end.get("swap_used_mb")
    result = {
        "profile_id": profile_id,
        "name": profile["name"],
        "base_url": profile["base_url"].rstrip("/"),
        "model": profile["model"],
        "fingerprint": fingerprint,
        "advertised_context_tokens": int(profile["context_limit"]),
        "configured_output_cap_tokens": int(profile["output_cap"]),
        "measured_input_budgets": measured_inputs,
        "max_verified_input_tokens": max(passing_input_sizes) if passing_input_sizes else None,
        "input_budget_tokens": enforced_input_budget,
        "verified_output_budget": verified_output_tokens,
        "output_budget_tokens": verified_output_tokens,
        "measured_output_probes": {
            str(item["requested_output_cap_tokens"]): {
                "passed": item["integrity_ok"],
                "reported_completion_tokens": item["completion_tokens"],
                "finish_reason": item["finish_reason"],
            }
            for item in output_results
        },
        "max_verified_output_probe_tokens": verified_output_tokens,
        "tested_concurrency": sorted(attempted_levels),
        "stable_concurrency": stable_goodput_widths,
        "max_verified_concurrency": maximum_verified,
        "recommended_concurrency": recommended,
        "slot_options": profile.get("slot_options", {}),
        "goodput_targets_ms": {
            str(target): {
                key: value * 1000 if value is not None else None
                for key, value in class_targets[target].items()
            }
            for target in valid_buckets
        },
        "serial_latency_medians_seconds": serial_class_medians,
        "goodput_definition": "correct requests meeting TTFT, TPOT, and E2E targets per minute",
        "capacity_trials": trials,
        "resources_start": resources_start,
        "resources_end": resources_end,
        "resource_guard_passed": overall_resource_ok,
        "resource_guard_reason": overall_resource_reason,
        "swap_used_delta_mb": swap_end - swap_start if swap_start is not None and swap_end is not None else None,
        "stop_reason": stop_reason,
        "selection_fallback": None if stable_goodput_widths else "no_width_met_all_input_class_slos",
        "created_at": _now(),
        "cache_status": "calibrated",
        "cache_invalidation_reason": cache_invalidation_reason,
    }
    _save_json(cache_path, result)
    return result
