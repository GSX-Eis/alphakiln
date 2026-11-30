"""Bundle probe rendering and dumper date-assignment helpers."""

import ast


def _replace_dates(source: str, start: str, end: str) -> str:
    dates = {"start_date": start, "end_date": end}
    tree = ast.parse(source)
    scopes = [tree.body]
    mains = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    ]
    if len(mains) == 1:
        scopes.append(mains[0].body)

    bindings = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and node.id in dates
        and not isinstance(node.ctx, ast.Load)
    ]
    for body in scopes:
        assignments = {
            node.targets[0].id: node.value
            for node in body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and node.targets[0] in bindings
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        }
        if assignments.keys() == dates.keys() and len(bindings) == len(dates):
            break
    else:
        raise ValueError(
            "alignment_dumper_date_assignments_required: assign start_date and end_date "
            "once using string literals, at module level or directly inside main()"
        )

    # AST columns are UTF-8 byte offsets. Change only the literal spans.
    lines = source.encode("utf-8").splitlines(keepends=True)
    for name, value in sorted(
        assignments.items(),
        key=lambda item: (item[1].lineno, item[1].col_offset),
        reverse=True,
    ):
        first, last = value.lineno - 1, value.end_lineno - 1
        lines[first : last + 1] = [
            lines[first][:value.col_offset]
            + repr(dates[name]).encode("utf-8")
            + lines[last][value.end_col_offset:]
        ]
    return b"".join(lines).decode("utf-8")


def render_bundle_probe(candidate: str) -> str:
    """Use the candidate's exact factor code, requirement slice and bundle binding."""
    return candidate + '''

def dump_factor_values(stocks, asof, pool_history=None):
    """Return the bundle's factor cross-section for a completed as-of timestamp."""
    initialize(None)
    return compute_bundle_factors(list(stocks), asof, pool_history)
'''
