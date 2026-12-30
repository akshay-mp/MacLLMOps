def wrap_text(payload):
    text = payload.get("text", "")
    if not isinstance(text, str):
        return []
    return [" ".join(line.split()) for line in text.splitlines()]
