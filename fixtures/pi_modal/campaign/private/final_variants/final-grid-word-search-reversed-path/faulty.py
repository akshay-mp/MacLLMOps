def find_grid_words(payload):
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
