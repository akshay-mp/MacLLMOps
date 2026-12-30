def roman_numerals(payload):
    pairs = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
             (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
             (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    def encode(value):
        if type(value) is not int or not 1 <= value <= 3999:
            return None
        parts = []
        for amount, symbol in pairs:
            count, value = divmod(value, amount)
            parts.append(symbol * count)
        return "".join(parts)
    def decode(value):
        if not isinstance(value, str) or not value:
            return None
        values = {symbol: amount for amount, symbol in pairs
                  if len(symbol) == 1}
        total, index = 0, 0
        while index < len(value):
            if index + 1 < len(value) and value[index:index + 2] in ("CM", "CD", "XC", "XL", "IX", "IV"):
                total += values[value[index + 1]] - values[value[index]]
                index += 2
            elif value[index] in values:
                total += values[value[index]]
                index += 1
            else:
                return None
        return total if encode(total) == value else None
    return {"encoded": [encode(value) for value in payload.get("encode", [])],
            "decoded": [decode(value) for value in payload.get("decode", [])]}
