def account_totals(payload):
    totals = {}
    for row in payload.get("entries", []):
        if isinstance(row, dict) and type(row.get("cents")) is int and row.get("account"):
            key = str(row["account"])
            totals[key] = totals.get(key, 0) + row["cents"]
    return {key: totals[key] for key in sorted(totals)}
