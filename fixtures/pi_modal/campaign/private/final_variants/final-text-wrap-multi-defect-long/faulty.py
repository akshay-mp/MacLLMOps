def wrap_text(payload):
    text = payload.get("text", "")
    return [" ".join(text.split())]
