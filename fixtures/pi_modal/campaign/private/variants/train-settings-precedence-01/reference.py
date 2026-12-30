def resolve_settings(payload):
    result = {}
    for layer in ("defaults", "environment", "cli"):
        for key, value in payload.get(layer, {}).items():
            normalized = str(key).strip().lower()
            if normalized:
                result[normalized] = value
    return result
