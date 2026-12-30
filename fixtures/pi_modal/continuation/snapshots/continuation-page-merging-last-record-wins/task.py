def merge_pages(payload):
    result, positions = [], {}
    for page in payload.get("pages", []):
        for item in page.get("items", []):
            if item.get("id") in positions: result[positions[item["id"]]] = item
            else:
                positions[item.get("id")] = len(result); result.append(item)
    return result
