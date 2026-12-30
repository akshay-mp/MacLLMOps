def normalize_labels(payload):
    result, seen = [], set()
    for value in payload.get("labels", []):
        raw = str(value).lower()
        if raw not in seen:
            seen.add(raw)
            normalized = raw.strip().casefold()
            if normalized:
                result.append(normalized)
    return result
