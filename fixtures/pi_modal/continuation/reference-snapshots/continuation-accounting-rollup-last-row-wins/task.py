def account_totals(payload):
    totals = {}
    for row in payload.get("entries", []):
        if not isinstance(row, dict):
            continue
        account = str(row.get("account", "")).strip()
        cents = row.get("cents")
        if not account or type(cents) is not int:
            continue
        totals[account] = totals.get(account, 0) + cents
    return {key: totals[key] for key in sorted(totals)}
