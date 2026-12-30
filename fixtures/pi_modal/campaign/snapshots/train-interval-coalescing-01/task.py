def merge_intervals(payload):
    return sorted([[row["start"], row["end"]] for row in payload.get("intervals", [])])
