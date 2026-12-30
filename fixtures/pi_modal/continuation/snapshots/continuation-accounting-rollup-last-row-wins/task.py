def account_totals(payload):
    totals = {}
    for row in payload.get("entries", []):
        if isinstance(row, dict) and type(row.get("cents")) is int and str(row.get("account", "")).strip():
            totals[str(row["account"]).strip()] = row["cents"]
    return {key: totals[key] for key in sorted(totals)}
