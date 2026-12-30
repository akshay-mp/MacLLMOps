def parse_markdown_todos(payload):
    import re
    pattern = re.compile(r"^( *)(?:[-*+]) +\[([ xX])\] +(.*)$")
    result = []
    for i, line in enumerate(payload.get("lines", []), 1):
        match = pattern.match(line) if isinstance(line, str) else None
        if match:
            result.append({"line": i, "indent": len(match.group(1)),
                           "done": match.group(2) == "x", "text": match.group(3).strip()})
    return result
