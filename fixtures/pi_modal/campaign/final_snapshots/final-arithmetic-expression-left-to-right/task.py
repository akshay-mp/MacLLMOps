def evaluate_expression(payload):
    import re
    tokens = re.findall(r"\d+|[+*-]", payload.get("expression", "").replace(" ", ""))
    if not tokens:
        raise ValueError("empty")
    result = int(tokens[0])
    for op, token in zip(tokens[1::2], tokens[2::2]):
        number = int(token)
        result = result + number if op == "+" else result - number if op == "-" else result * number
    return result
