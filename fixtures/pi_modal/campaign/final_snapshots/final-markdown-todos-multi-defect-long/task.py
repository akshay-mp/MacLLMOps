def parse_markdown_todos(payload):
    import re
    pattern = re.compile(r"^[-*] +\[([ x])\] +(.*)$")
    return [{"line": i, "indent": 0, "done": m.group(1) == "x", "text": m.group(2)}
            for i, line in enumerate(payload.get("lines", []))
            if isinstance(line, str) and (m := pattern.match(line))]
