def merge_intervals(payload):
    intervals = []
    for row in payload.get("intervals", []):
        if not isinstance(row, dict):
            continue
        start, end = row.get("start"), row.get("end")
        if type(start) is int and type(end) is int and start <= end:
            intervals.append([start, end])
    intervals.sort()
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
