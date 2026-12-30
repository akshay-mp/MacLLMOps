def evaluate_expression(payload):
    import re
    text = payload.get("expression", "")
    text = text.replace("-", "").replace("+", "")
    return sum(map(int, re.findall(r"\d+", text)))
