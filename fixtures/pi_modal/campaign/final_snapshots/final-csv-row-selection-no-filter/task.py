def select_csv_rows(payload):
    import csv
    import io
    rows = csv.DictReader(io.StringIO(payload.get("text", "")))
    return [{column: row[column] for column in payload.get("columns", [])} for row in rows]
