"""Original, stdlib-only contracts for the held-out coding campaign.

Each recipe is intentionally independent of the training recipe catalog.  The
first input returned by :func:`inputs` is suitable for a public example; the
remaining inputs exercise hidden edge cases.  This module contains no runner,
network access, or external dependencies.
"""

from __future__ import annotations

import csv
import io
import re
from typing import Any


RECIPES: dict[str, dict[str, str]] = {
    "arithmetic-expression": {
        "function": "evaluate_expression",
        "description": (
            "Evaluate an integer expression containing decimal integer literals, "
            "whitespace, unary +/-, parentheses, and binary +, -, *. Multiplication "
            "binds more tightly than addition/subtraction; unary signs bind most "
            "tightly. Raise ValueError for any invalid or incomplete expression."
        ),
        "starter": '''def evaluate_expression(payload):
    return int(payload.get("expression", "0"))
''',
        "reference": '''def evaluate_expression(payload):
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
''',
    },
    "csv-row-selection": {
        "function": "select_csv_rows",
        "description": (
            "Read CSV text with the standard CSV quoting rules. The first row is a "
            "header with unique names. Select rows whose `where` column exactly "
            "matches its string `equals` value, then project the requested `columns` "
            "in order. Ignore data rows with the wrong field count. Raise ValueError "
            "when the header is absent/ambiguous or a requested column is missing."
        ),
        "starter": '''def select_csv_rows(payload):
    lines = payload.get("text", "").splitlines()
    return [dict(zip(payload.get("columns", []), line.split(",")))
            for line in lines[1:]]
''',
        "reference": '''def select_csv_rows(payload):
    import csv
    import io
    text = payload.get("text", "")
    columns = payload.get("columns", [])
    where = payload.get("where", {})
    if not isinstance(text, str) or not isinstance(columns, list) or not isinstance(where, dict):
        raise ValueError("invalid request")
    try:
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        header = next(reader, None)
        if not header or len(set(header)) != len(header):
            raise ValueError("missing or ambiguous header")
        filter_column = where.get("column")
        if filter_column not in header or any(column not in header for column in columns):
            raise ValueError("unknown column")
        result = []
        for row in reader:
            if len(row) != len(header):
                continue
            values = dict(zip(header, row))
            if values[filter_column] == str(where.get("equals", "")):
                result.append({column: values[column] for column in columns})
        return result
    except csv.Error as exc:
        raise ValueError("malformed CSV") from exc
''',
    },
    "sequence-diff": {
        "function": "sequence_diff",
        "description": (
            "Return a deterministic shortest edit script transforming `before` into "
            "`after`. Each operation is `{op, value}` where op is `equal`, `delete`, "
            "or `insert`. Preserve item values and order. When equally short scripts "
            "are possible, prefer deleting from `before` before inserting from `after`."
        ),
        "starter": '''def sequence_diff(payload):
    before, after = payload.get("before", []), payload.get("after", [])
    return [{"op": "equal", "value": left} for left, right in zip(before, after)
            if left == right]
''',
        "reference": '''def sequence_diff(payload):
    before = list(payload.get("before", []))
    after = list(payload.get("after", []))
    rows, cols = len(before), len(after)
    # LCS lengths let reconstruction choose a shortest insert/delete script.
    dp = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows - 1, -1, -1):
        for j in range(cols - 1, -1, -1):
            if before[i] == after[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    result, i, j = [], 0, 0
    while i < rows and j < cols:
        if before[i] == after[j]:
            result.append({"op": "equal", "value": before[i]})
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            result.append({"op": "delete", "value": before[i]})
            i += 1
        else:
            result.append({"op": "insert", "value": after[j]})
            j += 1
    result.extend({"op": "delete", "value": value} for value in before[i:])
    result.extend({"op": "insert", "value": value} for value in after[j:])
    return result
''',
    },
    "roman-numerals": {
        "function": "roman_numerals",
        "description": (
            "Encode each integer in `encode` as a canonical Roman numeral and decode "
            "each string in `decode`. Support the standard subtractive notation from "
            "1 through 3999. Return `{encoded: [...], decoded: [...]}`; invalid input "
            "items produce None in their corresponding result list."
        ),
        "starter": '''def roman_numerals(payload):
    return {"encoded": [str(value) for value in payload.get("encode", [])],
            "decoded": [0 for _ in payload.get("decode", [])]}
''',
        "reference": '''def roman_numerals(payload):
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
''',
    },
    "markdown-todos": {
        "function": "parse_markdown_todos",
        "description": (
            "Extract Markdown unordered-list checkboxes from `lines`. Recognize `-`, "
            "`*`, and `+` markers, a checkbox `[ ]`, `[x]`, or `[X]`, and at least one "
            "space between tokens. Return items with 1-based source `line`, exact "
            "leading-space count as `indent`, boolean `done`, and stripped `text`. "
            "Ignore all other lines."
        ),
        "starter": '''def parse_markdown_todos(payload):
    return [{"text": line} for line in payload.get("lines", [])
            if "[ ]" in line]
''',
        "reference": '''def parse_markdown_todos(payload):
    import re
    pattern = re.compile(r"^( *)(?:[-*+]) +\\[([ xX])\\] +(.*)$")
    result = []
    for number, line in enumerate(payload.get("lines", []), 1):
        if not isinstance(line, str):
            continue
        match = pattern.match(line)
        if match:
            result.append({"line": number, "indent": len(match.group(1)),
                           "done": match.group(2).lower() == "x",
                           "text": match.group(3).strip()})
    return result
''',
    },
    "rolling-statistics": {
        "function": "rolling_statistics",
        "description": (
            "Filter `values` to finite int/float values (booleans are invalid), then "
            "compute min, max, and median for each full contiguous window of positive "
            "integer size `window`. Return rows `{start, min, max, median}` with start "
            "as the index in the filtered values. An invalid window or no full window "
            "returns an empty list."
        ),
        "starter": '''def rolling_statistics(payload):
    values = payload.get("values", [])
    return [{"start": i, "min": min(values), "max": max(values),
             "median": sum(values) / len(values)}
            for i in range(len(values))]
''',
        "reference": '''def rolling_statistics(payload):
    import math
    window = payload.get("window")
    if type(window) is not int or window <= 0:
        return []
    values = [value for value in payload.get("values", [])
              if isinstance(value, (int, float)) and not isinstance(value, bool)
              and math.isfinite(value)]
    result = []
    for start in range(len(values) - window + 1):
        ordered = sorted(values[start:start + window])
        middle = window // 2
        median = ordered[middle] if window % 2 else (ordered[middle - 1] + ordered[middle]) / 2
        result.append({"start": start, "min": ordered[0], "max": ordered[-1],
                       "median": median})
    return result
''',
    },
    "grid-word-search": {
        "function": "find_grid_words",
        "description": (
            "For each requested word, find the first path in a ragged grid of single "
            "character strings. Search start cells row-major, then the eight neighboring "
            "directions in row-major offset order. A path may not reuse a cell; there is "
            "no wrapping. Return a list preserving requested-word order, each item "
            "`{word, path}` where path is a list of `[row, column]` pairs or None. Empty "
            "words have an empty path. Matching is case-sensitive."
        ),
        "starter": '''def find_grid_words(payload):
    grid = payload.get("grid", [])
    return [{"word": word, "path": [[0, i] for i in range(len(word))]}
            for word in payload.get("words", [])]
''',
        "reference": '''def find_grid_words(payload):
    grid = payload.get("grid", [])
    directions = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                  if dr != 0 or dc != 0]
    def find(word):
        if word == "":
            return []
        def visit(row, column, offset, used, path):
            if row < 0 or row >= len(grid) or column < 0 or column >= len(grid[row]):
                return None
            if (row, column) in used or grid[row][column] != word[offset]:
                return None
            next_path = path + [[row, column]]
            if offset + 1 == len(word):
                return next_path
            next_used = used | {(row, column)}
            for dr, dc in directions:
                result = visit(row + dr, column + dc, offset + 1, next_used, next_path)
                if result is not None:
                    return result
            return None
        for row, cells in enumerate(grid):
            for column in range(len(cells)):
                result = visit(row, column, 0, set(), [])
                if result is not None:
                    return result
        return None
    return [{"word": word, "path": find(word)} for word in payload.get("words", [])]
''',
    },
    "text-wrap": {
        "function": "wrap_text",
        "description": (
            "Wrap each source line of `text` independently to a positive integer "
            "`width`, counting Python string characters. Collapse runs of whitespace "
            "between words to one space, trim leading/trailing whitespace, and preserve "
            "empty source lines as empty output lines. Do not split long words; place "
            "each long word on its own line. Return the wrapped lines as a list."
        ),
        "starter": '''def wrap_text(payload):
    return payload.get("text", "").splitlines()
''',
        "reference": '''def wrap_text(payload):
    text = payload.get("text", "")
    width = payload.get("width")
    if not isinstance(text, str) or type(width) is not int or width <= 0:
        return []
    result = []
    for paragraph in text.splitlines():
        words = paragraph.split()
        if not words:
            result.append("")
            continue
        line = ""
        for word in words:
            if not line:
                line = word
            elif len(line) + 1 + len(word) <= width:
                line += " " + word
            else:
                result.append(line)
                line = word
        result.append(line)
    return result
''',
    },
}


def inputs(recipe: str, index: int, difficulty: str) -> list[dict[str, Any]]:
    """Return one public input followed by independent private edge cases."""
    seed = index + 1
    cases: dict[str, list[dict[str, Any]]] = {
        "arithmetic-expression": [
            {"expression": "2 + 3 * (4 - 1)"},
            {"expression": " -(8 + 2) * 3 + 5 "},
            {"expression": "--7 * (2 + 1) - 4"},
            {"expression": f"({seed} + 12) * -2 - 3 * 4"},
            {"expression": "((1 + 2) * (3 + 4)) - 5"},
            {"expression": "4 + * 2"},
        ],
        "csv-row-selection": [
            {"text": "name,team,note\nAda,blue,ready\nLin,red,hold\n", "where": {"column": "team", "equals": "blue"}, "columns": ["name", "note"]},
            {"text": 'name,team,note\r\n"Ada, Jr.",blue,"ready, soon"\r\nLin,red,hold\r\n', "where": {"column": "team", "equals": "blue"}, "columns": ["note", "name"]},
            {"text": 'id,tag,body\n1,x,"line one\nline two"\n2,y,plain\n', "where": {"column": "tag", "equals": "x"}, "columns": ["id", "body"]},
            {"text": "a,b,c\n1,yes,ok\n2,no\n3,yes,also\n", "where": {"column": "b", "equals": "yes"}, "columns": ["c", "a"]},
            {"text": "code,flag\n001,true\n002,false\n", "where": {"column": "flag", "equals": "false"}, "columns": ["code", "flag"]},
            {"text": "x,x\n1,1\n", "where": {"column": "x", "equals": "1"}, "columns": ["x"]},
        ],
        "sequence-diff": [
            {"before": ["red", "green", "blue"], "after": ["red", "gold", "blue"]},
            {"before": ["a", "b", "a"], "after": ["b", "a", "b"]},
            {"before": [], "after": ["new", "items"]},
            {"before": [seed, seed + 1, seed + 2], "after": [seed, seed + 2, seed + 3]},
            {"before": ["same", "same", "tail"], "after": ["same", "tail", "same"]},
            {"before": [1, 2, 3, 4], "after": []},
        ],
        "roman-numerals": [
            {"encode": [4, 9, 58, 1994], "decode": ["IV", "IX", "LVIII", "MCMXCIV"]},
            {"encode": [1, 3999, 0, True], "decode": ["I", "MMMCMXCIX", "IIII", "VX"]},
            {"encode": [40, 90, 400, 900], "decode": ["XL", "XC", "CD", "CM"]},
            {"encode": [seed + 14, 944, -1], "decode": ["MCM", "IC", ""]},
            {"encode": [2024, 1666], "decode": ["MMXXIV", "MDCLXVI", "MMMM"]},
            {"encode": [], "decode": [None, "iv", "IIV"]},
        ],
        "markdown-todos": [
            {"lines": ["# Plan", "- [ ] Draft", "  * [x] Review", "+ [X] Ship", "- [x] "]},
            {"lines": ["text [ ] not a task", "\t- [ ] tab indentation", "   - [ ] nested", "  - [ ] spaced   text  "]},
            {"lines": ["- [ ]one", "- [] missing state", "- [x] done", "* [ ] task", "+ [X] DONE"]},
            {"lines": ["  - [ ] item " + str(seed), "- [ ] item " + str(seed), "   * [x] child"]},
            {"lines": ["1. [ ] numbered", "- [z] bad state", "-- [ ] doubled", "* [ ] valid"]},
            {"lines": ["", " - [ ] leading space", "   + [x] deeper", "- [ ]end"]},
        ],
        "rolling-statistics": [
            {"values": [4, 1, 9, 2], "window": 3},
            {"values": [1, 2, 3, 4, 5], "window": 2},
            {"values": [8, True, 2.5, "skip", -1], "window": 2},
            {"values": [seed, seed + 2, seed - 1, seed + 4], "window": 3},
            {"values": [7, 7, 7], "window": 1},
            {"values": [1, 2], "window": 0},
        ],
        "grid-word-search": [
            {"grid": ["CATS", "RTAE", "DOGS"], "words": ["CAT", "STAR", "DOG", "CRD", "CAC", "MISSING"]},
            {"grid": ["AB", "CD"], "words": ["AC", "BD", "AD", "ABC", ""]},
            {"grid": ["AX", "BA", "XX"], "words": ["ABA", "AAA", "XBA"]},
            {"grid": ["one", "two", "three"], "words": ["one", "ot", "twe", "three"]},
            {"grid": ["A", "BC", "DEF"], "words": ["ACE", "FED", "BCD", "F"]},
            {"grid": [], "words": ["A", "", "XY"]},
        ],
        "text-wrap": [
            {"text": "Small\nwords fit on a line", "width": 12},
            {"text": "  alpha   beta gamma  \n\nlast", "width": 10},
            {"text": "verylongword x y", "width": 4},
            {"text": "a\tb c\nd e", "width": 3},
            {"text": "Unicode café naïve", "width": 8},
            {"text": f"seed-{seed} padded words", "width": 7},
        ],
    }
    if recipe not in cases:
        raise KeyError(f"unknown holdout recipe: {recipe}")
    # Long tasks receive all five private cases; bounded tasks use three.
    private_count = 5 if difficulty == "long" else 3
    return cases[recipe][:1 + private_count]


def _mutation(recipe: str, variant: str, defect: str, source: str,
              difficulty: str = "bounded") -> dict[str, str]:
    return {
        "id": variant,
        "defect": defect,
        "difficulty": difficulty,
        "visible_case": "public-0",
        "source": source,
    }


# Five distinct repair starting points per family.  The first is the original
# deliberately incomplete starter.  The remaining variants isolate common but
# materially different mistakes; the final long variant combines defects.
MUTATIONS: dict[str, list[dict[str, str]]] = {
    "arithmetic-expression": [
        _mutation("arithmetic-expression", "starter", "only accepts a single integer literal", RECIPES["arithmetic-expression"]["starter"]),
        _mutation("arithmetic-expression", "sum-literals", "discards operators, precedence, and grouping", '''def evaluate_expression(payload):
    import re
    return sum(int(token) for token in re.findall(r"\\d+", payload.get("expression", "")))
'''),
        _mutation("arithmetic-expression", "left-to-right", "ignores multiplication precedence and parentheses", '''def evaluate_expression(payload):
    import re
    tokens = re.findall(r"\\d+|[+*-]", payload.get("expression", "").replace(" ", ""))
    if not tokens:
        raise ValueError("empty")
    result = int(tokens[0])
    for op, token in zip(tokens[1::2], tokens[2::2]):
        number = int(token)
        result = result + number if op == "+" else result - number if op == "-" else result * number
    return result
'''),
        _mutation("arithmetic-expression", "no-unary", "treats unary signs as absent and sums literals", '''def evaluate_expression(payload):
    import re
    text = payload.get("expression", "")
    text = text.replace("-", "").replace("+", "")
    return sum(map(int, re.findall(r"\\d+", text)))
'''),
        _mutation("arithmetic-expression", "multi-defect-long", "drops grouping, signs, and multiplication semantics", '''def evaluate_expression(payload):
    import re
    text = payload.get("expression", "")
    if "(" in text or ")" in text:
        return 0
    return sum(int(value) for value in re.findall(r"\\d+", text))
''', "long"),
    ],
    "csv-row-selection": [
        _mutation("csv-row-selection", "starter", "splits raw lines on commas and skips filtering", RECIPES["csv-row-selection"]["starter"]),
        _mutation("csv-row-selection", "no-filter", "projects every row without applying the predicate", '''def select_csv_rows(payload):
    import csv
    import io
    rows = csv.DictReader(io.StringIO(payload.get("text", "")))
    return [{column: row[column] for column in payload.get("columns", [])} for row in rows]
'''),
        _mutation("csv-row-selection", "wrong-filter-column", "compares the first field instead of the requested header", '''def select_csv_rows(payload):
    import csv
    import io
    rows = csv.DictReader(io.StringIO(payload.get("text", "")))
    first = rows.fieldnames[0]
    where = payload.get("where", {})
    return [{column: row[column] for column in payload.get("columns", [])}
            for row in rows if row[first] == where.get("equals")]
'''),
        _mutation("csv-row-selection", "unprojected", "filters correctly but returns every CSV field", '''def select_csv_rows(payload):
    import csv
    import io
    rows = csv.DictReader(io.StringIO(payload.get("text", "")))
    where = payload.get("where", {})
    return [row for row in rows if row.get(where.get("column")) == where.get("equals")]
'''),
        _mutation("csv-row-selection", "multi-defect-long", "uses physical lines, ignores quoting, filtering, and field-count checks", '''def select_csv_rows(payload):
    lines = payload.get("text", "").splitlines()
    header = lines[0].split(",") if lines else []
    return [dict(zip(header, line.split(","))) for line in lines[1:]]
''', "long"),
    ],
    "sequence-diff": [
        _mutation("sequence-diff", "starter", "keeps only equal elements at matching positions", RECIPES["sequence-diff"]["starter"]),
        _mutation("sequence-diff", "replace-op", "emits a non-contract replace operation for changed positions", '''def sequence_diff(payload):
    before, after = payload.get("before", []), payload.get("after", [])
    result = []
    for left, right in zip(before, after):
        result.append({"op": "equal", "value": left} if left == right
                      else {"op": "replace", "before": left, "after": right})
    result.extend({"op": "insert", "value": value} for value in after[len(before):])
    result.extend({"op": "delete", "value": value} for value in before[len(after):])
    return result
'''),
        _mutation("sequence-diff", "prefix-only", "preserves only common prefix and appends the target remainder", '''def sequence_diff(payload):
    before, after = payload.get("before", []), payload.get("after", [])
    common = 0
    while common < min(len(before), len(after)) and before[common] == after[common]:
        common += 1
    return ([{"op": "equal", "value": value} for value in before[:common]]
            + [{"op": "insert", "value": value} for value in after[common:]])
'''),
        _mutation("sequence-diff", "drop-deletions", "emits target inserts but never removes old values", '''def sequence_diff(payload):
    before, after = payload.get("before", []), payload.get("after", [])
    return ([{"op": "equal", "value": value} for value in before if value in after]
            + [{"op": "insert", "value": value} for value in after if value not in before])
'''),
        _mutation("sequence-diff", "multi-defect-long", "matches only same-position values and omits deletion operations", '''def sequence_diff(payload):
    before, after = payload.get("before", []), payload.get("after", [])
    result = [{"op": "equal", "value": left} for left, right in zip(before, after) if left == right]
    result.extend({"op": "insert", "value": value} for value in after if value not in before)
    return result
''', "long"),
    ],
    "roman-numerals": [
        _mutation("roman-numerals", "starter", "stringifies values and returns zero for every numeral", RECIPES["roman-numerals"]["starter"]),
        _mutation("roman-numerals", "additive-encoder", "encodes without subtractive forms", '''def roman_numerals(payload):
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
'''),
        _mutation("roman-numerals", "additive-decoder", "adds every numeral character instead of subtractive pairs", '''def roman_numerals(payload):
    values = {"I":1,"V":5,"X":10,"L":50,"C":100,"D":500,"M":1000}
    decoded = [sum(values.get(char, 0) for char in value) if isinstance(value, str) else None
               for value in payload.get("decode", [])]
    return {"encoded": [None for _ in payload.get("encode", [])], "decoded": decoded}
'''),
        _mutation("roman-numerals", "single-symbol-decoder", "decodes only single-symbol numerals", '''def roman_numerals(payload):
    values = {"I":1,"V":5,"X":10,"L":50,"C":100,"D":500,"M":1000}
    decoded = [values.get(value) if isinstance(value, str) and len(value) == 1 else None
               for value in payload.get("decode", [])]
    return {"encoded": [None for _ in payload.get("encode", [])], "decoded": decoded}
'''),
        _mutation("roman-numerals", "multi-defect-long", "uses additive encoding/decoding and accepts out-of-range values", '''def roman_numerals(payload):
    symbols = [(1000,"M"),(500,"D"),(100,"C"),(50,"L"),(10,"X"),(5,"V"),(1,"I")]
    encoded = []
    for value in payload.get("encode", []):
        out = ""
        for amount, symbol in symbols:
            count, value = divmod(value, amount)
            out += symbol * count
        encoded.append(out)
    return {"encoded": encoded, "decoded": [0 for _ in payload.get("decode", [])]}
''', "long"),
    ],
    "markdown-todos": [
        _mutation("markdown-todos", "starter", "finds any unchecked marker as text and misses checked tasks", RECIPES["markdown-todos"]["starter"]),
        _mutation("markdown-todos", "dash-only", "recognizes only dash bullets and omits other valid markers", '''def parse_markdown_todos(payload):
    import re
    pattern = re.compile(r"^( *)(?:-) +\\[([ xX])\\] +(.*)$")
    return [{"line": i, "indent": len(m.group(1)), "done": m.group(2).lower() == "x",
             "text": m.group(3).strip()}
            for i, line in enumerate(payload.get("lines", []), 1)
            if isinstance(line, str) and (m := pattern.match(line))]
'''),
        _mutation("markdown-todos", "line-zero-based", "reports zero-based source line numbers", '''def parse_markdown_todos(payload):
    import re
    pattern = re.compile(r"^( *)(?:[-*+]) +\\[([ xX])\\] +(.*)$")
    return [{"line": i, "indent": len(m.group(1)), "done": m.group(2).lower() == "x",
             "text": m.group(3).strip()}
            for i, line in enumerate(payload.get("lines", []))
            if isinstance(line, str) and (m := pattern.match(line))]
'''),
        _mutation("markdown-todos", "checkbox-case", "treats uppercase X as unchecked", '''def parse_markdown_todos(payload):
    import re
    pattern = re.compile(r"^( *)(?:[-*+]) +\\[([ xX])\\] +(.*)$")
    result = []
    for i, line in enumerate(payload.get("lines", []), 1):
        match = pattern.match(line) if isinstance(line, str) else None
        if match:
            result.append({"line": i, "indent": len(match.group(1)),
                           "done": match.group(2) == "x", "text": match.group(3).strip()})
    return result
'''),
        _mutation("markdown-todos", "multi-defect-long", "omits plus bullets, loses indentation, and uses zero-based numbering", '''def parse_markdown_todos(payload):
    import re
    pattern = re.compile(r"^[-*] +\\[([ x])\\] +(.*)$")
    return [{"line": i, "indent": 0, "done": m.group(1) == "x", "text": m.group(2)}
            for i, line in enumerate(payload.get("lines", []))
            if isinstance(line, str) and (m := pattern.match(line))]
''', "long"),
    ],
    "rolling-statistics": [
        _mutation("rolling-statistics", "starter", "repeats global statistics instead of computing windows", RECIPES["rolling-statistics"]["starter"]),
        _mutation("rolling-statistics", "nonoverlapping", "advances by full window sizes and skips overlapping windows", '''def rolling_statistics(payload):
    values, window = payload.get("values", []), payload.get("window", 0)
    result = []
    for start in range(0, len(values) - window + 1, window):
        part = sorted(values[start:start + window])
        middle = window // 2
        median = part[middle] if window % 2 else (part[middle - 1] + part[middle]) / 2
        result.append({"start": start, "min": part[0], "max": part[-1], "median": median})
    return result
'''),
        _mutation("rolling-statistics", "mean-as-median", "reports the arithmetic mean in place of the median", '''def rolling_statistics(payload):
    values, window = payload.get("values", []), payload.get("window", 0)
    if type(window) is not int or window <= 0:
        return []
    return [{"start": i, "min": min(values[i:i+window]), "max": max(values[i:i+window]),
             "median": sum(values[i:i+window]) / window}
            for i in range(len(values) - window + 1)]
'''),
        _mutation("rolling-statistics", "sorted-before-windowing", "sorts the full series before taking contiguous windows", '''def rolling_statistics(payload):
    values = sorted(payload.get("values", []))
    window = payload.get("window", 0)
    if type(window) is not int or window <= 0:
        return []
    result = []
    for i in range(len(values) - window + 1):
        part = values[i:i + window]
        middle = window // 2
        median = part[middle] if window % 2 else (part[middle - 1] + part[middle]) / 2
        result.append({"start": i, "min": part[0], "max": part[-1], "median": median})
    return result
'''),
        _mutation("rolling-statistics", "multi-defect-long", "uses disjoint windows, includes booleans, and takes the upper median", '''def rolling_statistics(payload):
    values, window = payload.get("values", []), payload.get("window", 0)
    if not isinstance(window, int) or window <= 0:
        return []
    result = []
    for start in range(0, len(values) - window + 1, window):
        ordered = sorted(values[start:start + window])
        result.append({"start": start, "min": ordered[0], "max": ordered[-1],
                       "median": ordered[window // 2]})
    return result
''', "long"),
    ],
    "grid-word-search": [
        _mutation("grid-word-search", "starter", "assumes every word is a prefix of the first grid row", RECIPES["grid-word-search"]["starter"]),
        _mutation("grid-word-search", "horizontal-only", "searches rightward only and misses vertical/diagonal paths", '''def find_grid_words(payload):
    grid = payload.get("grid", [])
    output = []
    for word in payload.get("words", []):
        found = [] if word == "" else None
        if word:
            for row, cells in enumerate(grid):
                for column in range(len(cells)):
                    if all(column + offset < len(cells) and cells[column + offset] == char
                           for offset, char in enumerate(word)):
                        found = [[row, column + offset] for offset in range(len(word))]
                        break
                if found is not None:
                    break
        output.append({"word": word, "path": found})
    return output
'''),
        _mutation("grid-word-search", "reversed-path", "returns valid path coordinates in reverse order", '''def find_grid_words(payload):
    grid = payload.get("grid", [])
    output = []
    for word in payload.get("words", []):
        path = None
        if word == "":
            path = []
        else:
            for row, cells in enumerate(grid):
                for col in range(len(cells)):
                    if cells[col:col + len(word)] == word:
                        path = [[row, c] for c in range(col + len(word) - 1, col - 1, -1)]
                        break
                if path is not None:
                    break
        output.append({"word": word, "path": path})
    return output
'''),
        _mutation("grid-word-search", "reusable-cells", "allows reusing the same coordinate within a word path", '''def find_grid_words(payload):
    grid = payload.get("grid", [])
    directions = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    def find(word):
        if not word:
            return []
        def walk(r, c, i, path):
            if r < 0 or r >= len(grid) or c < 0 or c >= len(grid[r]) or grid[r][c] != word[i]:
                return None
            path = path + [[r, c]]
            if i + 1 == len(word):
                return path
            for dr, dc in directions:
                result = walk(r + dr, c + dc, i + 1, path)
                if result is not None:
                    return result
            return None
        for r, row in enumerate(grid):
            for c in range(len(row)):
                result = walk(r, c, 0, [])
                if result is not None:
                    return result
        return None
    return [{"word": word, "path": find(word)} for word in payload.get("words", [])]
'''),
        _mutation("grid-word-search", "multi-defect-long", "checks only right/down neighbors, assumes a rectangular grid, and wraps at row ends", '''def find_grid_words(payload):
    grid = payload.get("grid", [])
    output = []
    for word in payload.get("words", []):
        path = [] if not word else None
        if word and grid:
            flat = "".join(grid)
            start = flat.find(word)
            if start >= 0:
                path = [[start // len(grid[0]), start % len(grid[0]) + i] for i in range(len(word))]
        output.append({"word": word, "path": path})
    return output
''', "long"),
    ],
    "text-wrap": [
        _mutation("text-wrap", "starter", "returns raw input lines without wrapping or whitespace normalization", RECIPES["text-wrap"]["starter"]),
        _mutation("text-wrap", "hard-slice", "cuts strings at fixed character offsets, even inside words", '''def wrap_text(payload):
    text, width = payload.get("text", ""), payload.get("width", 0)
    if type(width) is not int or width <= 0:
        return []
    return [line[i:i+width] for line in text.splitlines() for i in range(0, len(line), width)]
'''),
        _mutation("text-wrap", "no-wrap", "normalizes whitespace but never limits line width", '''def wrap_text(payload):
    text = payload.get("text", "")
    if not isinstance(text, str):
        return []
    return [" ".join(line.split()) for line in text.splitlines()]
'''),
        _mutation("text-wrap", "global-paragraph", "joins source lines and loses paragraph boundaries", '''def wrap_text(payload):
    text = payload.get("text", "")
    width = payload.get("width", 1)
    words = text.split()
    result, line = [], ""
    for word in words:
        if line and len(line) + len(word) + 1 > width:
            result.append(line)
            line = word
        else:
            line = word if not line else line + " " + word
    if line:
        result.append(line)
    return result
'''),
        _mutation("text-wrap", "multi-defect-long", "does not wrap words, collapses paragraphs, and ignores invalid widths", '''def wrap_text(payload):
    text = payload.get("text", "")
    return [" ".join(text.split())]
''', "long"),
    ],
}

