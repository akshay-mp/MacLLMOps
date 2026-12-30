def merge_pages(payload):
    seen, result = set(), []
    for page in payload.get("pages", []):
        for item in page.get("items", []):
            key = item.get("id")
            if not key or key in seen: continue
            seen.add(key); result.append(item)
    return result
