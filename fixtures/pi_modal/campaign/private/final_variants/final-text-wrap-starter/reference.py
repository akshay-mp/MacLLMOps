def wrap_text(payload):
    text = payload.get("text", "")
    width = payload.get("width")
    if not isinstance(text, str) or type(width) is not int or width <= 0:
        return []
    result = []
    for paragraph in text.splitlines():
        words = paragraph.split()
        if not words:
            result.append("")
            continue
        line = ""
        for word in words:
            if not line:
                line = word
            elif len(line) + 1 + len(word) <= width:
                line += " " + word
            else:
                result.append(line)
                line = word
        result.append(line)
    return result
