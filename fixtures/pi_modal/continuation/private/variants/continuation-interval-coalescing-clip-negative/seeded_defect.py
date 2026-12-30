def merge_intervals(payload):
    rows = sorted([[max(0, x["start"]), max(0, x["end"])] for x in payload.get("intervals", []) if x["start"] <= x["end"]])
    merged = []
    for start, end in rows:
        if merged and start <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], end)
        else: merged.append([start, end])
    return merged
