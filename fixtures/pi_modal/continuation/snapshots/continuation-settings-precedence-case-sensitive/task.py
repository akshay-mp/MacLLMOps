def resolve_settings(payload):
    result = {}
    for layer in ("defaults", "environment", "cli"):
        result.update(payload.get(layer, {}))
    return result
