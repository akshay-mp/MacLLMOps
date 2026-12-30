def rolling_statistics(payload):
    values, window = payload.get("values", []), payload.get("window", 0)
    if not isinstance(window, int) or window <= 0:
        return []
    result = []
    for start in range(0, len(values) - window + 1, window):
        ordered = sorted(values[start:start + window])
        result.append({"start": start, "min": ordered[0], "max": ordered[-1],
                       "median": ordered[window // 2]})
    return result
