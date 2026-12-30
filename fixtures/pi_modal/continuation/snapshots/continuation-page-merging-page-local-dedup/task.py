def merge_pages(payload):
    result = []
    for page in payload.get("pages", []):
        seen = set()
        for item in page.get("items", []):
            if item.get("id") not in seen:
                seen.add(item.get("id")); result.append(item)
    return result
