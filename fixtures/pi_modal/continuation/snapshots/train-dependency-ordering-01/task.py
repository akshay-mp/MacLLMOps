def dependency_order(payload):
    return sorted(payload.get("dependencies", {}))
