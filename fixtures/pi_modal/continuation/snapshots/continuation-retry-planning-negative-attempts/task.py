def retry_delays(payload):
    attempts = payload.get("attempts", 0)
    return [min(payload.get("base_seconds", 0) * payload.get("factor", 2) ** i, payload.get("max_seconds", 0)) for i in range(max(1, attempts))]
