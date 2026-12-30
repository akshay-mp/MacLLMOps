def retry_delays(payload):
    return [payload.get("base_seconds", 0)] * payload.get("attempts", 0)
