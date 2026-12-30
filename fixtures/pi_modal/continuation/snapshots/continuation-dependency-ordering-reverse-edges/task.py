def dependency_order(payload):
    deps = payload.get("dependencies", {}); result, seen = [], set()
    def visit(node):
        if node in seen: return
        seen.add(node); result.append(node)
        for item in sorted(deps.get(node, [])): visit(item)
    for node in sorted(deps): visit(node)
    return result
