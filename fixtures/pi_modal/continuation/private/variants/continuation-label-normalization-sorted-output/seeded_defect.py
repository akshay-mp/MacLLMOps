def normalize_labels(payload):
    return sorted({str(value).strip().casefold() for value in payload.get("labels", []) if str(value).strip()})
