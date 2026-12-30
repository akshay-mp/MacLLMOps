def resolve_settings(payload):
    result = {}
    for layer in ("defaults", "cli"):
        for key, value in payload.get(layer, {}).items():
            name = str(key).strip().lower()
            if name: result[name] = value
    return result
