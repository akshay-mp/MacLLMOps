"""Distinct seeded defects for the eight original training-only task families."""

MUTATIONS = {
    "label-normalization": [
        ("trim-without-dedup", "trims and lowercases but keeps repeated labels", '''def normalize_labels(payload):
    return [str(value).strip().lower() for value in payload.get("labels", []) if str(value).strip()]
'''),
        ("sorted-output", "deduplicates but sorts instead of preserving first-seen order", '''def normalize_labels(payload):
    return sorted({str(value).strip().casefold() for value in payload.get("labels", []) if str(value).strip()})
'''),
        ("ascii-case-only", "uses lower rather than Unicode casefold", '''def normalize_labels(payload):
    result, seen = [], set()
    for value in payload.get("labels", []):
        normalized = str(value).strip().lower()
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result
'''),
        ("dedup-before-trim", "deduplicates raw labels before canonical trimming", '''def normalize_labels(payload):
    result, seen = [], set()
    for value in payload.get("labels", []):
        raw = str(value).lower()
        if raw not in seen:
            seen.add(raw)
            normalized = raw.strip().casefold()
            if normalized:
                result.append(normalized)
    return result
'''),
        ("multidefect-unordered", "combines missing trimming, Unicode folding, and stable ordering", '''def normalize_labels(payload):
    return list({str(value).lower() for value in payload.get("labels", []) if value})
'''),
    ],
    "accounting-rollup": [
        ("drops-refunds", "ignores negative refund rows", '''def account_totals(payload):
    totals = {}
    for row in payload.get("entries", []):
        if isinstance(row, dict) and isinstance(row.get("cents"), int) and row["cents"] > 0:
            name = str(row.get("account", "")).strip()
            if name: totals[name] = totals.get(name, 0) + row["cents"]
    return {key: totals[key] for key in sorted(totals)}
'''),
        ("last-row-wins", "keeps the last amount for each account instead of summing rows", '''def account_totals(payload):
    totals = {}
    for row in payload.get("entries", []):
        if isinstance(row, dict) and type(row.get("cents")) is int and str(row.get("account", "")).strip():
            totals[str(row["account"]).strip()] = row["cents"]
    return {key: totals[key] for key in sorted(totals)}
'''),
        ("no-trim", "treats padded account names as separate accounts", '''def account_totals(payload):
    totals = {}
    for row in payload.get("entries", []):
        if isinstance(row, dict) and type(row.get("cents")) is int and row.get("account"):
            key = str(row["account"])
            totals[key] = totals.get(key, 0) + row["cents"]
    return {key: totals[key] for key in sorted(totals)}
'''),
        ("coerces-invalid-cents", "converts malformed cent values instead of ignoring those rows", '''def account_totals(payload):
    totals = {}
    for row in payload.get("entries", []):
        if isinstance(row, dict):
            account = str(row.get("account", "")).strip()
            if account:
                try: cents = int(row.get("cents", 0))
                except (TypeError, ValueError): cents = 0
                totals[account] = totals.get(account, 0) + cents
    return {key: totals[key] for key in sorted(totals)}
'''),
        ("multidefect-positive-last", "drops refunds and overwrites repeated account totals", '''def account_totals(payload):
    totals = {}
    for row in payload.get("entries", []):
        if isinstance(row, dict) and type(row.get("cents")) is int and row["cents"] > 0:
            totals[str(row.get("account", ""))] = row["cents"]
    return totals
'''),
    ],
    "stock-reservation": [
        ("partial-fulfillment", "partially accepts requests that do not fit", '''def reserve_stock(payload):
    stock = dict(payload.get("stock", {})); accepted, rejected = [], []
    for request in payload.get("requests", []):
        sku, qty = request.get("sku"), request.get("quantity", 0)
        amount = min(max(qty, 0), stock.get(sku, 0))
        if amount:
            stock[sku] -= amount; accepted.append(request.get("id"))
        else:
            rejected.append(request.get("id"))
    return {"accepted": accepted, "rejected": rejected, "stock": stock}
'''),
        ("no-decrement", "checks each request against original stock without reserving accepted units", '''def reserve_stock(payload):
    stock = dict(payload.get("stock", {})); accepted, rejected = [], []
    for request in payload.get("requests", []):
        sku, qty = request.get("sku"), request.get("quantity")
        if type(qty) is int and qty > 0 and stock.get(sku, 0) >= qty:
            accepted.append(request.get("id"))
        else: rejected.append(request.get("id"))
    return {"accepted": accepted, "rejected": rejected, "stock": stock}
'''),
        ("reject-exact-fit", "rejects requests that exactly consume available stock", '''def reserve_stock(payload):
    stock = dict(payload.get("stock", {})); accepted, rejected = [], []
    for request in payload.get("requests", []):
        sku, qty = request.get("sku"), request.get("quantity")
        if type(qty) is int and qty > 0 and stock.get(sku, 0) > qty:
            stock[sku] -= qty; accepted.append(request.get("id"))
        else: rejected.append(request.get("id"))
    return {"accepted": accepted, "rejected": rejected, "stock": stock}
'''),
        ("accept-zero", "accepts zero-quantity requests", '''def reserve_stock(payload):
    stock = dict(payload.get("stock", {})); accepted, rejected = [], []
    for request in payload.get("requests", []):
        sku, qty = request.get("sku"), request.get("quantity")
        if type(qty) is int and qty >= 0 and stock.get(sku, 0) >= qty:
            stock[sku] -= qty; accepted.append(request.get("id"))
        else: rejected.append(request.get("id"))
    return {"accepted": accepted, "rejected": rejected, "stock": stock}
'''),
        ("multidefect-unsafe-stock", "accepts nonpositive lines and does not enforce sequential availability", '''def reserve_stock(payload):
    stock = dict(payload.get("stock", {})); accepted, rejected = [], []
    for request in payload.get("requests", []):
        sku, qty = request.get("sku"), request.get("quantity", 0)
        if stock.get(sku, 0) >= qty:
            stock[sku] = stock.get(sku, 0) - qty; accepted.append(request.get("id"))
        else: rejected.append(request.get("id"))
    return {"accepted": accepted, "rejected": rejected, "stock": stock}
'''),
    ],
    "interval-coalescing": [
        ("strict-overlap", "does not merge intervals that touch at an endpoint", '''def merge_intervals(payload):
    rows = sorted([[x["start"], x["end"]] for x in payload.get("intervals", []) if x["start"] <= x["end"]])
    merged = []
    for start, end in rows:
        if merged and start < merged[-1][1]: merged[-1][1] = max(merged[-1][1], end)
        else: merged.append([start, end])
    return merged
'''),
        ("input-order-only", "does not sort intervals before coalescing", '''def merge_intervals(payload):
    merged = []
    for row in payload.get("intervals", []):
        start, end = row["start"], row["end"]
        if merged and start <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], end)
        else: merged.append([start, end])
    return merged
'''),
        ("drop-points", "drops valid zero-length point intervals", '''def merge_intervals(payload):
    rows = sorted([[x["start"], x["end"]] for x in payload.get("intervals", []) if x["start"] < x["end"]])
    merged = []
    for start, end in rows:
        if merged and start <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], end)
        else: merged.append([start, end])
    return merged
'''),
        ("clip-negative", "clips ranges at zero even when negative coordinates are valid", '''def merge_intervals(payload):
    rows = sorted([[max(0, x["start"]), max(0, x["end"])] for x in payload.get("intervals", []) if x["start"] <= x["end"]])
    merged = []
    for start, end in rows:
        if merged and start <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], end)
        else: merged.append([start, end])
    return merged
'''),
        ("multidefect-one-pass", "retains input order and fails to merge touching intervals", '''def merge_intervals(payload):
    merged = []
    for row in payload.get("intervals", []):
        start, end = row["start"], row["end"]
        if merged and start < merged[-1][1]: merged[-1][1] = max(merged[-1][1], end)
        else: merged.append([start, end])
    return merged
'''),
    ],
    "page-merging": [
        ("last-record-wins", "replaces the first record with a later duplicate ID", '''def merge_pages(payload):
    result, positions = [], {}
    for page in payload.get("pages", []):
        for item in page.get("items", []):
            if item.get("id") in positions: result[positions[item["id"]]] = item
            else:
                positions[item.get("id")] = len(result); result.append(item)
    return result
'''),
        ("sorted-output", "sorts records by ID instead of preserving encounter order", '''def merge_pages(payload):
    unique = {}
    for page in payload.get("pages", []):
        for item in page.get("items", []): unique.setdefault(item.get("id"), item)
    return [unique[key] for key in sorted(unique)]
'''),
        ("falsy-id-drop", "drops valid zero-valued identifiers", '''def merge_pages(payload):
    seen, result = set(), []
    for page in payload.get("pages", []):
        for item in page.get("items", []):
            key = item.get("id")
            if not key or key in seen: continue
            seen.add(key); result.append(item)
    return result
'''),
        ("page-local-dedup", "deduplicates within a page but not across pages", '''def merge_pages(payload):
    result = []
    for page in payload.get("pages", []):
        seen = set()
        for item in page.get("items", []):
            if item.get("id") not in seen:
                seen.add(item.get("id")); result.append(item)
    return result
'''),
        ("multidefect-sort-last", "sorts output and lets later duplicate records overwrite the first", '''def merge_pages(payload):
    records = {}
    for page in payload.get("pages", []):
        for item in page.get("items", []): records[item.get("id")] = item
    return [records[key] for key in sorted(records)]
'''),
    ],
    "retry-planning": [
        ("uncapped-growth", "uses exponential growth but ignores the configured ceiling", '''def retry_delays(payload):
    return [payload.get("base_seconds", 0) * payload.get("factor", 2) ** i for i in range(payload.get("attempts", 0))]
'''),
        ("one-based-exponent", "starts exponential growth at factor-to-the-first-power", '''def retry_delays(payload):
    return [min(payload.get("base_seconds", 0) * payload.get("factor", 2) ** (i + 1), payload.get("max_seconds", 0)) for i in range(max(0, payload.get("attempts", 0)))]
'''),
        ("rounded-delays", "rounds fractional delays to whole seconds", '''def retry_delays(payload):
    return [round(min(payload.get("base_seconds", 0) * payload.get("factor", 2) ** i, payload.get("max_seconds", 0))) for i in range(max(0, payload.get("attempts", 0)))]
'''),
        ("negative-attempts", "emits one delay even when no retries are requested", '''def retry_delays(payload):
    attempts = payload.get("attempts", 0)
    return [min(payload.get("base_seconds", 0) * payload.get("factor", 2) ** i, payload.get("max_seconds", 0)) for i in range(max(1, attempts))]
'''),
        ("multidefect-no-validation", "ignores the ceiling and mishandles nonpositive attempts", '''def retry_delays(payload):
    return [payload.get("base_seconds", 0) * payload.get("factor", 2) ** (i + 1) for i in range(max(1, payload.get("attempts", 0)))]
'''),
    ],
    "dependency-ordering": [
        ("reverse-edges", "places each component before its prerequisites", '''def dependency_order(payload):
    deps = payload.get("dependencies", {}); result, seen = [], set()
    def visit(node):
        if node in seen: return
        seen.add(node); result.append(node)
        for item in sorted(deps.get(node, [])): visit(item)
    for node in sorted(deps): visit(node)
    return result
'''),
        ("omit-external", "omits prerequisites not used as mapping keys", '''def dependency_order(payload):
    deps = payload.get("dependencies", {}); result, seen = [], set()
    def visit(node):
        if node in seen: return
        seen.add(node)
        for item in sorted(deps.get(node, [])):
            if item in deps: visit(item)
        result.append(node)
    for node in sorted(deps): visit(node)
    return result
'''),
        ("input-order", "uses insertion order for prerequisites, making tie order unstable", '''def dependency_order(payload):
    deps = payload.get("dependencies", {}); result, seen = [], set()
    def visit(node):
        if node in seen: return
        seen.add(node)
        for item in deps.get(node, []): visit(item)
        result.append(node)
    for node in deps: visit(node)
    return result
'''),
        ("silent-cycle", "returns a partial order rather than raising on cycles", '''def dependency_order(payload):
    deps = payload.get("dependencies", {}); result, active, seen = [], set(), set()
    def visit(node):
        if node in seen or node in active: return
        active.add(node)
        for item in sorted(deps.get(node, [])): visit(item)
        active.remove(node); seen.add(node); result.append(node)
    for node in sorted(deps): visit(node)
    return result
'''),
        ("multidefect-reverse-cycle", "places nodes before prerequisites and silently accepts cycles", '''def dependency_order(payload):
    deps = payload.get("dependencies", {}); result, active, seen = [], set(), set()
    def visit(node):
        if node in seen or node in active: return
        active.add(node); result.append(node)
        for item in sorted(deps.get(node, [])): visit(item)
        active.remove(node); seen.add(node)
    for node in sorted(deps): visit(node)
    return result
'''),
    ],
    "settings-precedence": [
        ("environment-wins", "allows environment values to override command-line values", '''def resolve_settings(payload):
    result = {}
    for layer in ("defaults", "cli", "environment"):
        for key, value in payload.get(layer, {}).items(): result[str(key).strip().lower()] = value
    return result
'''),
        ("case-sensitive", "does not normalize setting names before merging", '''def resolve_settings(payload):
    result = {}
    for layer in ("defaults", "environment", "cli"):
        result.update(payload.get(layer, {}))
    return result
'''),
        ("skip-environment", "ignores environment overrides entirely", '''def resolve_settings(payload):
    result = {}
    for layer in ("defaults", "cli"):
        for key, value in payload.get(layer, {}).items():
            name = str(key).strip().lower()
            if name: result[name] = value
    return result
'''),
        ("retain-empty-key", "keeps blank normalized setting names", '''def resolve_settings(payload):
    result = {}
    for layer in ("defaults", "environment", "cli"):
        for key, value in payload.get(layer, {}).items(): result[str(key).strip().lower()] = value
    return result
'''),
        ("multidefect-no-normalization", "ignores environment values and preserves unnormalized keys", '''def resolve_settings(payload):
    result = dict(payload.get("defaults", {})); result.update(payload.get("cli", {})); return result
'''),
    ],
}
