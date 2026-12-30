def reserve_stock(payload):
    stock = dict(payload.get("stock", {}))
    accepted, rejected = [], []
    for request in payload.get("requests", []):
        sku, quantity = request.get("sku"), request.get("quantity")
        request_id = request.get("id")
        if (not isinstance(sku, str) or type(quantity) is not int or quantity <= 0
                or stock.get(sku, 0) < quantity):
            rejected.append(request_id)
            continue
        stock[sku] -= quantity
        accepted.append(request_id)
    return {"accepted": accepted, "rejected": rejected, "stock": stock}
