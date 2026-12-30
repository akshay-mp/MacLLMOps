def normalize_labels(payload):
    result = []
    seen = set()
    for value in payload.get("labels", []):
        normalized = str(value).strip().casefold()
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result
