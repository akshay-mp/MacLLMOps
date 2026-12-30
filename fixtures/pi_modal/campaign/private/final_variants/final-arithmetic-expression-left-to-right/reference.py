def evaluate_expression(payload):
    text = payload.get("expression", "")
    if not isinstance(text, str):
        raise ValueError("expression must be text")
    position = 0

    def skip_space():
        nonlocal position
        while position < len(text) and text[position].isspace():
            position += 1

    def atom():
        nonlocal position
        skip_space()
        if position < len(text) and text[position] in "+-":
            sign = -1 if text[position] == "-" else 1
            position += 1
            return sign * atom()
        if position < len(text) and text[position] == "(":
            position += 1
            value = expression()
            skip_space()
            if position >= len(text) or text[position] != ")":
                raise ValueError("missing closing parenthesis")
            position += 1
            return value
        start = position
        while position < len(text) and "0" <= text[position] <= "9":
            position += 1
        if start == position:
            raise ValueError("expected integer or parenthesis")
        return int(text[start:position])

    def product():
        nonlocal position
        value = atom()
        while True:
            skip_space()
            if position >= len(text) or text[position] != "*":
                return value
            position += 1
            value *= atom()

    def expression():
        nonlocal position
        value = product()
        while True:
            skip_space()
            if position >= len(text) or text[position] not in "+-":
                return value
            operator = text[position]
            position += 1
            right = product()
            value = value + right if operator == "+" else value - right

    skip_space()
    if position == len(text):
        raise ValueError("empty expression")
    result = expression()
    skip_space()
    if position != len(text):
        raise ValueError("unexpected character")
    return result
