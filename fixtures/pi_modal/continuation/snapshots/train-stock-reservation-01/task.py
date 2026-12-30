def reserve_stock(payload):
    stock = dict(payload.get("stock", {}))
    accepted = []
    rejected = []
    for request in payload.get("requests", []):
        stock[request["sku"]] = stock.get(request["sku"], 0) - request["quantity"]
        accepted.append(request["id"])
    return {"accepted": accepted, "rejected": rejected, "stock": stock}
