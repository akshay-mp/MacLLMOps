def retry_delays(payload):
    return [min(payload.get("base_seconds", 0) * payload.get("factor", 2) ** (i + 1), payload.get("max_seconds", 0)) for i in range(max(0, payload.get("attempts", 0)))]
