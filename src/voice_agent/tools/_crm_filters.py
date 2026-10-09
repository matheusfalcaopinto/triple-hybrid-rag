"""Encoding for values embedded in PostgREST logic-tree filters."""


def postgrest_logic_literal(value: str) -> str:
    """Quote one grammar value; SQL LIKE wildcards/escapes remain unchanged.

    The HTTP client owns URL encoding. Escape backslashes before quotes so
    commas/parentheses in caller text cannot become additional filter clauses.
    """
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'
