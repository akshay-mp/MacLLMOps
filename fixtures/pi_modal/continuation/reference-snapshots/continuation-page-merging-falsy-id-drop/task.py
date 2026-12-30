def merge_pages(payload):
    seen, result = set(), []
    for page in payload.get("pages", []):
        if not isinstance(page, dict):
            continue
        for item in page.get("items", []):
            if not isinstance(item, dict):
                continue
            item_id = item.get("id")
            if item_id is None or str(item_id) == "" or item_id in seen:
                continue
            seen.add(item_id)
            result.append(item)
    return result
