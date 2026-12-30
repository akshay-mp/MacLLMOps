def find_grid_words(payload):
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
