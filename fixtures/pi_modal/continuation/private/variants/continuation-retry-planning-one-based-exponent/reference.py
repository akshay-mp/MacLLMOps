def retry_delays(payload):
    attempts = payload.get("attempts", 0)
    base = payload.get("base_seconds", 0)
    factor = payload.get("factor", 2)
    ceiling = payload.get("max_seconds", base)
    if type(attempts) is not int or attempts <= 0:
        return []
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
               for value in (base, factor, ceiling)):
        return []
    if base < 0 or factor < 1 or ceiling < 0:
        return []
    return [min(base * (factor ** attempt), ceiling) for attempt in range(attempts)]
