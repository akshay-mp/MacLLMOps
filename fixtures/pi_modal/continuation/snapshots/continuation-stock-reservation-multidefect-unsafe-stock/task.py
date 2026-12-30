def reserve_stock(payload):
    stock = dict(payload.get("stock", {})); accepted, rejected = [], []
    for request in payload.get("requests", []):
        sku, qty = request.get("sku"), request.get("quantity", 0)
        if stock.get(sku, 0) >= qty:
            stock[sku] = stock.get(sku, 0) - qty; accepted.append(request.get("id"))
        else: rejected.append(request.get("id"))
    return {"accepted": accepted, "rejected": rejected, "stock": stock}
