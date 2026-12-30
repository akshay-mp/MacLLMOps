def account_totals(payload):
    totals = {}
    for row in payload.get("entries", []):
        if isinstance(row, dict) and isinstance(row.get("cents"), int) and row["cents"] > 0:
            name = str(row.get("account", "")).strip()
            if name: totals[name] = totals.get(name, 0) + row["cents"]
    return {key: totals[key] for key in sorted(totals)}
