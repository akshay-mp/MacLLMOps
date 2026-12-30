def normalize_labels(payload):
    return [str(value).lower() for value in payload.get("labels", [])]
