def normalize_labels(payload):
    return list({str(value).lower() for value in payload.get("labels", []) if value})
