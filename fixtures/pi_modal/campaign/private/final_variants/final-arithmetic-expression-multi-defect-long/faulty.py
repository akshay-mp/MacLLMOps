def evaluate_expression(payload):
    import re
    text = payload.get("expression", "")
    if "(" in text or ")" in text:
        return 0
    return sum(int(value) for value in re.findall(r"\d+", text))
