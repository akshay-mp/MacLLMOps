def wrap_text(payload):
    text = payload.get("text", "")
    width = payload.get("width", 1)
    words = text.split()
    result, line = [], ""
    for word in words:
        if line and len(line) + len(word) + 1 > width:
            result.append(line)
            line = word
        else:
            line = word if not line else line + " " + word
    if line:
        result.append(line)
    return result
