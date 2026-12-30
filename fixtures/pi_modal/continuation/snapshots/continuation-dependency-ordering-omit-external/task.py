def dependency_order(payload):
    deps = payload.get("dependencies", {}); result, seen = [], set()
    def visit(node):
        if node in seen: return
        seen.add(node)
        for item in sorted(deps.get(node, [])):
            if item in deps: visit(item)
        result.append(node)
    for node in sorted(deps): visit(node)
    return result
