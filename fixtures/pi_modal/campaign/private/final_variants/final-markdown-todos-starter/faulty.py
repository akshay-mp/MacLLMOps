def parse_markdown_todos(payload):
    return [{"text": line} for line in payload.get("lines", [])
            if "[ ]" in line]
