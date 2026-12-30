def evaluate_expression(payload):
    return int(payload.get("expression", "0"))
