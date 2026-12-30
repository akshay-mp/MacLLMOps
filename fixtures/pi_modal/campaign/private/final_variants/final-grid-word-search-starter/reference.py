def find_grid_words(payload):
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
