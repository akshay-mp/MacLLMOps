def roman_numerals(payload):
    table = [(1000,"M"),(500,"D"),(100,"C"),(50,"L"),(10,"X"),(5,"V"),(1,"I")]
    encoded = []
    for value in payload.get("encode", []):
        if type(value) is not int or not 1 <= value <= 3999:
            encoded.append(None)
            continue
        out = ""
        for amount, symbol in table:
            count, value = divmod(value, amount)
            out += symbol * count
        encoded.append(out)
    return {"encoded": encoded, "decoded": [None for _ in payload.get("decode", [])]}
