def reserve_stock(payload):
    stock = dict(payload.get("stock", {})); accepted, rejected = [], []
    for request in payload.get("requests", []):
        sku, qty = request.get("sku"), request.get("quantity")
        if type(qty) is int and qty >= 0 and stock.get(sku, 0) >= qty:
            stock[sku] -= qty; accepted.append(request.get("id"))
        else: rejected.append(request.get("id"))
    return {"accepted": accepted, "rejected": rejected, "stock": stock}
