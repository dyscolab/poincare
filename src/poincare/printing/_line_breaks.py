"""Break long LaTeX math into lines that fit in a page.

Widths are estimates, in points, for the default 10pt font.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass

# Text width of an A4 or letter page with 2 cm margins, minus some tolerance.
PAGE_WIDTH = 450

_TOKEN = re.compile(r"\\(?:[A-Za-z]+|.)|\s+|.", re.DOTALL)
_WIDTHS = {
    "\\cdot": 8,
    "\\quad": 10,
    "\\rightarrow": 16,
    "\\ ": 4,
    "\\_": 5,
    "\\left": 0,
    "\\right": 0,
    "\\text": 0,
    "\\mathrm": 0,
    "\\operatorname": 0,
    ",": 5,
    ".": 3,
    "+": 12,
    "-": 12,
    "=": 13,
    "<": 13,
    ">": 13,
}
# Lower is better. Each level of parentheses adds 10.
_BREAK_BEFORE = {
    "\\rightarrow": 0,
    "\\le": 1,
    "\\ge": 1,
    "=": 1,
    "<": 1,
    ">": 1,
    "+": 2,
    "-": 2,
    "\\cdot": 5,
    "/": 5,
}


@dataclass(slots=True)
class _Unit:
    """Piece of LaTeX that cannot be broken."""

    text: str
    width: float
    penalty: int | None = None  # for a line break before this unit
    depth: int = 0  # change in the number of open parentheses


def break_lines(latex: str, width: float = PAGE_WIDTH) -> list[str]:
    """Split a math expression at its operators into lines of at most ``width`` points.

    Long names are split at underscores, and text at spaces.

    >>> break_lines("a + b")
    ['a + b']
    >>> break_lines("a + b + c + d", width=50)
    ['a + b + c', '{} + d']
    >>> break_lines(r"\\frac12 + \\frac {a}b")
    ['\\\\frac{1}{2} + \\\\frac{a}{b}']
    """
    units = list(_yield_units(latex, width))
    lines = []
    start = 0
    depth = 0  # open parentheses at the start of the line
    while start < len(units):
        end = _find_break(units, start, width)
        next_depth = depth + sum(u.depth for u in units[start:end])
        text = "".join(u.text for u in units[start:end]).strip()
        # Parentheses cannot span lines: close them with invisible delimiters.
        prefix = "\\left. " * depth
        if start > 0:
            prefix += "{} "  # keeps the spacing of a leading operator
        lines.append(prefix + text + " \\right." * next_depth)
        start = end
        depth = next_depth
    return lines or [latex]


def estimate_width(latex: str) -> float:
    return sum(u.width for u in _yield_units(latex, float("inf")))


def estimate_height(latex: str) -> int:
    """Number of text lines: fractions stack their numerator and denominator.

    >>> estimate_height(r"a + \\frac{b}{\\frac{c}{d}}")
    3
    """
    tokens = _TOKEN.findall(latex)
    height = 1
    i = 0
    while i < len(tokens):
        i += 1
        if tokens[i - 1] == "\\begin":
            _, rows, i = _read_environment(tokens, i)
            height = max(height, sum(estimate_height(r) for r in rows))
        elif tokens[i - 1] in ("\\frac", "\\dfrac"):
            numerator, i = _read_group(tokens, i)
            denominator, i = _read_group(tokens, i)
            stacked = estimate_height(numerator) + estimate_height(denominator)
            height = max(height, stacked)
    return height


def _find_break(units: list[_Unit], start: int, width: float) -> int:
    """Index of the first unit of the next line."""
    total = 0.0
    depth = 0
    best = None
    best_penalty = float("inf")
    for i in range(start, len(units)):
        unit = units[i]
        if unit.penalty is not None and i > start:
            # Avoid short lines, unless there is no other option.
            penalty = unit.penalty + 10 * depth + (1000 if total < width / 4 else 0)
            if penalty <= best_penalty:
                best, best_penalty = i, penalty
        total += unit.width
        depth += unit.depth
        if total > width and best is not None:
            return best
    return len(units)


def _yield_units(latex: str, width: float) -> Iterator[_Unit]:
    tokens = _TOKEN.findall(latex)
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if token in ("\\left", "\\right"):
            delimiter = tokens[i]
            i += 1
            yield _Unit(token + delimiter, 5, depth=1 if token == "\\left" else -1)
        elif token == "\\begin":
            # An environment, such as the cases of a piecewise, is not broken.
            text, rows, i = _read_environment(tokens, i)
            yield _Unit(text, max(estimate_width(r) for r in rows) + 10)
        elif token in ("\\frac", "\\dfrac"):
            numerator, i = _read_group(tokens, i)
            denominator, i = _read_group(tokens, i)
            size = max(estimate_width(numerator), estimate_width(denominator)) + 3
            if size > width:
                # Write it in one line, which can be broken.
                yield from _yield_units(
                    f"\\left({numerator}\\right) / \\left({denominator}\\right)", width
                )
            else:
                yield _Unit(f"{token}{{{numerator}}}{{{denominator}}}", size)
        elif token == "\\sqrt" and tokens[i : i + 1] == ["{"]:
            group, i = _read_group(tokens, i)
            size = estimate_width(group) + 10
            if size > width:
                # Write it as a power, which can be broken.
                yield from _yield_units(f"\\left({group}\\right)^{{1/2}}", width)
            else:
                yield _Unit(f"\\sqrt{{{group}}}", size)
        elif token in ("\\mathrm", "\\text") and tokens[i : i + 1] == ["{"]:
            group, i = _read_group(tokens, i)
            size = estimate_width(group)
            if size > width / 2:
                separator = r"(?<=\\_)" if token == "\\mathrm" else r"(?<=\s)"
                for n, part in enumerate(re.split(separator, group)):
                    text = f"{token}{{{part}}}"
                    yield _Unit(text, estimate_width(part), 8 if n > 0 else None)
            else:
                yield _Unit(f"{token}{{{group}}}", size)
        elif token == "{":
            group, i = _read_group(tokens, i - 1)
            yield _Unit(f"{{{group}}}", estimate_width(group))
        elif token in ("^", "_"):
            if i < len(tokens) and tokens[i] == "{":
                group, i = _read_group(tokens, i)
                yield _Unit(f"{token}{{{group}}}", 0.7 * estimate_width(group))
            else:
                yield _Unit(token, 0)
        elif token.isspace():
            yield _Unit(token, 0)
        else:
            # Signs are not surrounded by spaces, unlike binary operators.
            binary = 1 < i < len(tokens) and tokens[i - 2].isspace()
            binary = binary and tokens[i].isspace()
            penalty = _BREAK_BEFORE.get(token) if binary else None
            if i > 1 and tokens[i - 2] == "," and token == "\\quad":
                penalty = 1
            yield _Unit(token, _token_width(token), penalty)


def _read_environment(tokens: list[str], start: int) -> tuple[str, list[str], int]:
    """Read an environment after its \\begin token.

    Returns its text, the text of its rows, and the index of the token after it.
    """
    name, i = _read_group(tokens, start)
    body_start = i
    # Rows are split at the separators of this environment, not of nested ones.
    rows, row_start = [], i
    depth = 1
    while i < len(tokens):
        if tokens[i] == "\\begin":
            depth += 1
        elif tokens[i] == "\\end":
            depth -= 1
            if depth == 0:
                break
        elif tokens[i] == "\\\\" and depth == 1:
            rows.append("".join(tokens[row_start:i]))
            row_start = i + 1
        i += 1
    rows.append("".join(tokens[row_start:i]))
    body = "".join(tokens[body_start:i])
    _, end = _read_group(tokens, i + 1)
    text = f"\\begin{{{name}}}{body}\\end{{{name}}}"
    return text, [row.replace("&", " ") for row in rows], end


def _read_group(tokens: list[str], start: int) -> tuple[str, int]:
    """Argument at ``start``, without braces, and the index of the token after it."""
    while tokens[start].isspace():
        start += 1
    if tokens[start] != "{":
        return tokens[start], start + 1
    depth = 0
    for i in range(start, len(tokens)):
        depth += {"{": 1, "}": -1}.get(tokens[i], 0)
        if depth == 0:
            return "".join(tokens[start + 1 : i]), i + 1
    raise ValueError("unbalanced braces")


def _token_width(token: str) -> float:
    if token in _WIDTHS:
        return _WIDTHS[token]
    if token.startswith("\\"):
        # Function names, such as \exp, and symbols, such as \phi.
        return 5 * min(len(token) - 1, 4)
    return 7.5 if token.isupper() or token in "mw" else 5.3
