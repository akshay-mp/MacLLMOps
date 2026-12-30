def parse_markdown_todos(payload):
    import re
    pattern = re.compile(r"^( *)(?:[-*+]) +\[([ xX])\] +(.*)$")
    return [{"line": i, "indent": len(m.group(1)), "done": m.group(2).lower() == "x",
             "text": m.group(3).strip()}
            for i, line in enumerate(payload.get("lines", []))
            if isinstance(line, str) and (m := pattern.match(line))]
