def merge_pages(payload):
    return [item for page in payload.get("pages", []) for item in page.get("items", [])]
