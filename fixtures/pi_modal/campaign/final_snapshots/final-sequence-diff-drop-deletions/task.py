def sequence_diff(payload):
    before, after = payload.get("before", []), payload.get("after", [])
    return ([{"op": "equal", "value": value} for value in before if value in after]
            + [{"op": "insert", "value": value} for value in after if value not in before])
