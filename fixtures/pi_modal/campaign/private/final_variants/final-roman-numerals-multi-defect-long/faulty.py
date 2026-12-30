def roman_numerals(payload):
    symbols = [(1000,"M"),(500,"D"),(100,"C"),(50,"L"),(10,"X"),(5,"V"),(1,"I")]
    encoded = []
    for value in payload.get("encode", []):
        out = ""
        for amount, symbol in symbols:
            count, value = divmod(value, amount)
            out += symbol * count
        encoded.append(out)
    return {"encoded": encoded, "decoded": [0 for _ in payload.get("decode", [])]}
