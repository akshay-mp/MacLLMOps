def rolling_statistics(payload):
    values, window = payload.get("values", []), payload.get("window", 0)
    result = []
    for start in range(0, len(values) - window + 1, window):
        part = sorted(values[start:start + window])
        middle = window // 2
        median = part[middle] if window % 2 else (part[middle - 1] + part[middle]) / 2
        result.append({"start": start, "min": part[0], "max": part[-1], "median": median})
    return result
