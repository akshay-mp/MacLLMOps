def account_totals(payload):
    return sum(row.get("cents", 0) for row in payload.get("entries", []))
