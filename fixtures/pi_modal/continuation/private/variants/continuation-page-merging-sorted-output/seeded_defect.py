def merge_pages(payload):
    unique = {}
    for page in payload.get("pages", []):
        for item in page.get("items", []): unique.setdefault(item.get("id"), item)
    return [unique[key] for key in sorted(unique)]
