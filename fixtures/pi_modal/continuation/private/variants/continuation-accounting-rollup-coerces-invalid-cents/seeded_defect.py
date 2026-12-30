def account_totals(payload):
    totals = {}
    for row in payload.get("entries", []):
        if isinstance(row, dict):
            account = str(row.get("account", "")).strip()
            if account:
                try: cents = int(row.get("cents", 0))
                except (TypeError, ValueError): cents = 0
                totals[account] = totals.get(account, 0) + cents
    return {key: totals[key] for key in sorted(totals)}
