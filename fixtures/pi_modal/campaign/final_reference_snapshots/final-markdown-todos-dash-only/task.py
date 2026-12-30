def parse_markdown_todos(payload):
    import re
    pattern = re.compile(r"^( *)(?:[-*+]) +\[([ xX])\] +(.*)$")
    result = []
    for number, line in enumerate(payload.get("lines", []), 1):
        if not isinstance(line, str):
            continue
        match = pattern.match(line)
        if match:
            result.append({"line": number, "indent": len(match.group(1)),
                           "done": match.group(2).lower() == "x",
                           "text": match.group(3).strip()})
    return result
