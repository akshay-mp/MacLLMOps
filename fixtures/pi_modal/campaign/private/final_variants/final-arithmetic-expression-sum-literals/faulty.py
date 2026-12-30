def evaluate_expression(payload):
    import re
    return sum(int(token) for token in re.findall(r"\d+", payload.get("expression", "")))
