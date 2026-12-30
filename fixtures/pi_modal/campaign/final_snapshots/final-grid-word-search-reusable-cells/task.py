def find_grid_words(payload):
    grid = payload.get("grid", [])
    directions = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    def find(word):
        if not word:
            return []
        def walk(r, c, i, path):
            if r < 0 or r >= len(grid) or c < 0 or c >= len(grid[r]) or grid[r][c] != word[i]:
                return None
            path = path + [[r, c]]
            if i + 1 == len(word):
                return path
            for dr, dc in directions:
                result = walk(r + dr, c + dc, i + 1, path)
                if result is not None:
                    return result
            return None
        for r, row in enumerate(grid):
            for c in range(len(row)):
                result = walk(r, c, 0, [])
                if result is not None:
                    return result
        return None
    return [{"word": word, "path": find(word)} for word in payload.get("words", [])]
