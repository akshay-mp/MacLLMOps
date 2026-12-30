def wrap_text(payload):
    text, width = payload.get("text", ""), payload.get("width", 0)
    if type(width) is not int or width <= 0:
        return []
    return [line[i:i+width] for line in text.splitlines() for i in range(0, len(line), width)]
