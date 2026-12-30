def merge_intervals(payload):
    merged = []
    for row in payload.get("intervals", []):
        start, end = row["start"], row["end"]
        if merged and start <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], end)
        else: merged.append([start, end])
    return merged
