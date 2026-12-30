def rolling_statistics(payload):
    values, window = payload.get("values", []), payload.get("window", 0)
    if type(window) is not int or window <= 0:
        return []
    return [{"start": i, "min": min(values[i:i+window]), "max": max(values[i:i+window]),
             "median": sum(values[i:i+window]) / window}
            for i in range(len(values) - window + 1)]
