def roman_numerals(payload):
    return {"encoded": [str(value) for value in payload.get("encode", [])],
            "decoded": [0 for _ in payload.get("decode", [])]}
