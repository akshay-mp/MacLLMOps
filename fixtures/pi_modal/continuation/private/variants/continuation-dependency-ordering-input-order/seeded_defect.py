def dependency_order(payload):
    deps = payload.get("dependencies", {}); result, seen = [], set()
    def visit(node):
        if node in seen: return
        seen.add(node)
        for item in deps.get(node, []): visit(item)
        result.append(node)
    for node in deps: visit(node)
    return result
