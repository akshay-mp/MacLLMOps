def resolve_settings(payload):
    result = dict(payload.get("defaults", {}))
    result.update(payload.get("cli", {}))
    result.update(payload.get("environment", {}))
    return result
