def retry_delays(payload):
    return [payload.get("base_seconds", 0) * payload.get("factor", 2) ** (i + 1) for i in range(max(1, payload.get("attempts", 0)))]
