def select_csv_rows(payload):
    lines = payload.get("text", "").splitlines()
    return [dict(zip(payload.get("columns", []), line.split(",")))
            for line in lines[1:]]
