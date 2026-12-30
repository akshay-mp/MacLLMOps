def dependency_order(payload):
    dependencies = payload.get("dependencies", {})
    nodes = set(dependencies)
    for required in dependencies.values():
        nodes.update(required)
    temporary, permanent, result = set(), set(), []
    def visit(node):
        if node in permanent:
            return
        if node in temporary:
            raise ValueError("dependency cycle")
        temporary.add(node)
        for required in sorted(dependencies.get(node, [])):
            visit(required)
        temporary.remove(node)
        permanent.add(node)
        result.append(node)
    for node in sorted(nodes):
        visit(node)
    return result
