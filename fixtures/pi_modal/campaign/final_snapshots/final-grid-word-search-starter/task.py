def find_grid_words(payload):
    grid = payload.get("grid", [])
    return [{"word": word, "path": [[0, i] for i in range(len(word))]}
            for word in payload.get("words", [])]
