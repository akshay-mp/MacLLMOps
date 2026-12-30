def roman_numerals(payload):
    values = {"I":1,"V":5,"X":10,"L":50,"C":100,"D":500,"M":1000}
    decoded = [values.get(value) if isinstance(value, str) and len(value) == 1 else None
               for value in payload.get("decode", [])]
    return {"encoded": [None for _ in payload.get("encode", [])], "decoded": decoded}
