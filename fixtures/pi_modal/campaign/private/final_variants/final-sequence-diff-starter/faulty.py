def sequence_diff(payload):
    before, after = payload.get("before", []), payload.get("after", [])
    return [{"op": "equal", "value": left} for left, right in zip(before, after)
            if left == right]
