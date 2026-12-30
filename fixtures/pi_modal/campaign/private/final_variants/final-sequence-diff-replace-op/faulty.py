def sequence_diff(payload):
    before, after = payload.get("before", []), payload.get("after", [])
    result = []
    for left, right in zip(before, after):
        result.append({"op": "equal", "value": left} if left == right
                      else {"op": "replace", "before": left, "after": right})
    result.extend({"op": "insert", "value": value} for value in after[len(before):])
    result.extend({"op": "delete", "value": value} for value in before[len(after):])
    return result
