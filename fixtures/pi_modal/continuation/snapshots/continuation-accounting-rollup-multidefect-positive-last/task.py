def account_totals(payload):
    totals = {}
    for row in payload.get("entries", []):
        if isinstance(row, dict) and type(row.get("cents")) is int and row["cents"] > 0:
            totals[str(row.get("account", ""))] = row["cents"]
    return totals
