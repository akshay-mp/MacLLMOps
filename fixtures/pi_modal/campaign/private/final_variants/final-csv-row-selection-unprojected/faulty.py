def select_csv_rows(payload):
    import csv
    import io
    rows = csv.DictReader(io.StringIO(payload.get("text", "")))
    where = payload.get("where", {})
    return [row for row in rows if row.get(where.get("column")) == where.get("equals")]
