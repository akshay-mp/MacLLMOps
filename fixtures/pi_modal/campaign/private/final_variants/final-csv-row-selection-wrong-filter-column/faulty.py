def select_csv_rows(payload):
    import csv
    import io
    rows = csv.DictReader(io.StringIO(payload.get("text", "")))
    first = rows.fieldnames[0]
    where = payload.get("where", {})
    return [{column: row[column] for column in payload.get("columns", [])}
            for row in rows if row[first] == where.get("equals")]
