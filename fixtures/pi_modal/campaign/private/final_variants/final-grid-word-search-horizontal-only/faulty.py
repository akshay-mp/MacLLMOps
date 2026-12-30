def find_grid_words(payload):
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
