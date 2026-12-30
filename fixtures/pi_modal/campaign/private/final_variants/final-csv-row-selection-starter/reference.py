def select_csv_rows(payload):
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
