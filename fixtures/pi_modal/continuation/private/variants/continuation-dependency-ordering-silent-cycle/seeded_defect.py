def dependency_order(payload):
    deps = payload.get("dependencies", {}); result, active, seen = [], set(), set()
    def visit(node):
        if node in seen or node in active: return
        active.add(node)
        for item in sorted(deps.get(node, [])): visit(item)
        active.remove(node); seen.add(node); result.append(node)
    for node in sorted(deps): visit(node)
    return result
