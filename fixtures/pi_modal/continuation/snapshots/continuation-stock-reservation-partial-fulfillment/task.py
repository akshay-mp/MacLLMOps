def reserve_stock(payload):
    stock = dict(payload.get("stock", {})); accepted, rejected = [], []
    for request in payload.get("requests", []):
        sku, qty = request.get("sku"), request.get("quantity", 0)
        amount = min(max(qty, 0), stock.get(sku, 0))
        if amount:
            stock[sku] -= amount; accepted.append(request.get("id"))
        else:
            rejected.append(request.get("id"))
    return {"accepted": accepted, "rejected": rejected, "stock": stock}
