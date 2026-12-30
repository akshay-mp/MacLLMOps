def rolling_statistics(payload):
    import math
    window = payload.get("window")
    if type(window) is not int or window <= 0:
        return []
    values = [value for value in payload.get("values", [])
              if isinstance(value, (int, float)) and not isinstance(value, bool)
              and math.isfinite(value)]
    result = []
    for start in range(len(values) - window + 1):
        ordered = sorted(values[start:start + window])
        middle = window // 2
        median = ordered[middle] if window % 2 else (ordered[middle - 1] + ordered[middle]) / 2
        result.append({"start": start, "min": ordered[0], "max": ordered[-1],
                       "median": median})
    return result
