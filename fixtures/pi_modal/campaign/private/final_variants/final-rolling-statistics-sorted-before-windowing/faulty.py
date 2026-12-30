def rolling_statistics(payload):
    values = sorted(payload.get("values", []))
    window = payload.get("window", 0)
    if type(window) is not int or window <= 0:
        return []
    result = []
    for i in range(len(values) - window + 1):
        part = values[i:i + window]
        middle = window // 2
        median = part[middle] if window % 2 else (part[middle - 1] + part[middle]) / 2
        result.append({"start": i, "min": part[0], "max": part[-1], "median": median})
    return result
