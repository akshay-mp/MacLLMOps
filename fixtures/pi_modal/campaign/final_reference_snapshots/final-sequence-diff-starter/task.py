def sequence_diff(payload):
    before = list(payload.get("before", []))
    after = list(payload.get("after", []))
    rows, cols = len(before), len(after)
    # LCS lengths let reconstruction choose a shortest insert/delete script.
    dp = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows - 1, -1, -1):
        for j in range(cols - 1, -1, -1):
            if before[i] == after[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    result, i, j = [], 0, 0
    while i < rows and j < cols:
        if before[i] == after[j]:
            result.append({"op": "equal", "value": before[i]})
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            result.append({"op": "delete", "value": before[i]})
            i += 1
        else:
            result.append({"op": "insert", "value": after[j]})
            j += 1
    result.extend({"op": "delete", "value": value} for value in before[i:])
    result.extend({"op": "insert", "value": value} for value in after[j:])
    return result
