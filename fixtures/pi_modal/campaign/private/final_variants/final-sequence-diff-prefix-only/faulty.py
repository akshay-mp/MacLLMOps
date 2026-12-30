def sequence_diff(payload):
    before, after = payload.get("before", []), payload.get("after", [])
    common = 0
    while common < min(len(before), len(after)) and before[common] == after[common]:
        common += 1
    return ([{"op": "equal", "value": value} for value in before[:common]]
            + [{"op": "insert", "value": value} for value in after[common:]])
