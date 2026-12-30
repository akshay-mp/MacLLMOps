def sequence_diff(payload):
    before, after = payload.get("before", []), payload.get("after", [])
    result = [{"op": "equal", "value": left} for left, right in zip(before, after) if left == right]
    result.extend({"op": "insert", "value": value} for value in after if value not in before)
    return result
