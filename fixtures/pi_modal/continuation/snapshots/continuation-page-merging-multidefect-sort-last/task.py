def merge_pages(payload):
    records = {}
    for page in payload.get("pages", []):
        for item in page.get("items", []): records[item.get("id")] = item
    return [records[key] for key in sorted(records)]
