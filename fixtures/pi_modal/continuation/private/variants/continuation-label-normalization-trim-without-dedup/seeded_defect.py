def normalize_labels(payload):
    return [str(value).strip().lower() for value in payload.get("labels", []) if str(value).strip()]
