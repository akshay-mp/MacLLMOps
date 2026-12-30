def select_csv_rows(payload):
    lines = payload.get("text", "").splitlines()
    header = lines[0].split(",") if lines else []
    return [dict(zip(header, line.split(","))) for line in lines[1:]]
