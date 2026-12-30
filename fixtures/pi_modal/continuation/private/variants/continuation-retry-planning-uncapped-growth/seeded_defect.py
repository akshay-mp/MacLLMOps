def retry_delays(payload):
    return [payload.get("base_seconds", 0) * payload.get("factor", 2) ** i for i in range(payload.get("attempts", 0))]
