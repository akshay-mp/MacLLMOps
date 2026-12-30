def rolling_statistics(payload):
    values = payload.get("values", [])
    return [{"start": i, "min": min(values), "max": max(values),
             "median": sum(values) / len(values)}
            for i in range(len(values))]
