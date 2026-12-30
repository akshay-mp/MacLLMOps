def resolve_settings(payload):
    result = {}
    for layer in ("defaults", "environment", "cli"):
        for key, value in payload.get(layer, {}).items(): result[str(key).strip().lower()] = value
    return result
