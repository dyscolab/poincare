from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from io import StringIO, TextIOWrapper
from itertools import batched, zip_longest
from types import ModuleType
from typing import Any, Literal

import pint
from symbolite import Real
from symbolite.core import Value
from symbolite.impl import liblatex
from symbolite.impl.liblatex._latexexpr import LatexExpr
from symbolite.ops import substitute, translate, yield_named

from ..compile import (
    build_equation_maps,
    depends_on_at_least_one_variable_or_time,
    replace_algebraic_equations,
)
from ..types import (
    Constant,
    Derivative,
    Event,
    Independent,
    Node,
    Parameter,
    System,
    Variable,
    state_factor,
)
from ._line_breaks import PAGE_WIDTH, break_lines, estimate_height, estimate_width

type Latex = str

# Lines in each block of equations or table. Longer ones are split, since TeX runs
# out of memory with very long equation blocks, and tables cannot span pages.
EQUATION_LINES = 50
TABLE_LINES = 36


def default_name(name: Real) -> Latex:
    return f"\\text{{{name}}}".replace("_", "\\_")


def escape_underscores(name: Real) -> Latex:
    return str(name).replace("_", "\\_")


def math_normalize(name: Real) -> Latex:
    string = str(name).replace("_", "_{")
    if str(name) != string:
        return string + "}"
    else:
        return string


def parent_path(named: Node, base: Node, path):
    parent = named.parent
    if parent == base:
        return path
    else:
        return parent_path(parent, base, parent.name + "." + path)


def name_to_latex(name: str) -> Latex:
    """LaTeX for an identifier, with up to two nested subscripts.

    Names with more underscores, or with empty parts, are written literally.

    >>> name_to_latex("k_1")
    'k_{1}'
    >>> name_to_latex("k_a_b")
    'k_{a_{b}}'
    >>> name_to_latex("a_b_c_d")
    '\\\\mathrm{a\\\\_b\\\\_c\\\\_d}'
    >>> name_to_latex("a__b")
    '\\\\mathrm{a\\\\_\\\\_b}'
    >>> name_to_latex("sub.k_1")
    'sub.k_{1}'
    """
    parts = []
    for part in name.split("."):
        match part.split("_"):
            case [_]:
                parts.append(part)
            case [base, sub] if base and sub:
                parts.append(f"{base}_{{{sub}}}")
            case [base, sub, subsub] if base and sub and subsub:
                parts.append(f"{base}_{{{sub}_{{{subsub}}}}}")
            case _:
                parts.append("\\mathrm{" + part.replace("_", "\\_") + "}")
    return ".".join(parts)


@dataclass
class ToLatex:
    system: System | type[System]
    normalize_name: Callable[[Real], Latex] = default_name
    transform: dict[Real, str] = field(default_factory=dict)
    descriptions: dict[Real, str] | None = None
    replace_algebraics: bool = False

    def __post_init__(self):
        maps = build_equation_maps(self.system)
        if self.replace_algebraics:
            self.equations = replace_algebraic_equations(maps)
            self.func = self.equations.func
            # Substituted into the equations, so they need no row of their own.
            self.algebraics = {}
        else:
            self.equations = maps
            self.func, self.algebraics = maps.func

    def _name(self, x: Real) -> Latex:
        return normalize_eq(x, transform=self.transform, base=self.system)

    def _value(self, value) -> Latex:
        return normalize(value, transform=self.transform, base=self.system)

    def _description(self, x: Real) -> tuple[Latex, ...]:
        if self.descriptions is None:
            return ()
        if x in self.descriptions:
            return ("\\text{" + self.descriptions[x] + "}",)
        return ("-",)

    def yield_variables(
        self,
    ) -> Iterator[tuple[Latex, Latex, Latex] | tuple[Latex, Latex, Latex, Latex]]:
        for x in self.equations.variables:
            name = self._name(x)
            yield (name, self._value(x.initial), "-", *self._description(x))
            for order in range(1, x.equation_order or 1):
                d = x.derivatives[order]
                yield (
                    self._name(d),
                    self._value(d.initial),
                    latex_derivative(name, order),
                    *self._description(d),
                )

    def yield_parameters(
        self,
    ) -> Iterator[tuple[Latex, Latex, Latex] | tuple[Latex, Latex]]:
        # Parameters that depend on variables or time are kept separately
        # (algebraics). Unless replaced, the equations refer to them by name,
        # so list them with their defining expression.
        # Parameters that only events use are listed too.
        in_events = {
            named
            for event in self.events
            for value in (event.trigger, *event.changes, *event.changes.values())
            if isinstance(value, Value)
            for named in yield_named(value)
            if isinstance(named, Parameter) and named not in self.algebraics
        }
        parameters = sorted(
            {*self.equations.parameters, *self.algebraics, *in_events}, key=str
        )
        for x in parameters:
            yield (self._name(x), self._value(x.default), *self._description(x))

    @property
    def events(self) -> list[Event]:
        return sorted(self.system._yield(Event), key=str)

    def yield_events(self) -> Iterator[tuple[Latex, Latex, Latex]]:
        """Name, trigger and changes of each event.

        A Parameter that follows a new expression is written F \\leftarrow e,
        and a value computed at the event F := e evaluated at t^*.
        """
        for event in self.events:
            trigger = normalize_eq(event.trigger, self.transform, self.system)
            if not _is_comparison_trigger(event):
                direction = {1.0: "rising", -1.0: "falling", 0.0: "both"}[
                    event.direction
                ]
                trigger = f"{trigger} = 0\\ \\text{{({direction})}}"
            changes = []
            for target, value in event.changes.items():
                follows = isinstance(target, Parameter) and not event.frozen
                if follows:
                    changes.append(
                        f"{self._name(target)} \\leftarrow {self._value(value)}"
                    )
                else:
                    changes.append(
                        f"{self._name(target)} := \\left.{self._value(value)}"
                        "\\right|_{t^*}"
                    )
            if event.terminal:
                changes.append("\\text{stop}")
            yield (
                name_to_latex(parent_path(event, self.system, event.name)),
                trigger,
                ",\\ ".join(changes) if changes else "-",
            )

    def _derivative(self, variable: Variable, order: int) -> Latex:
        factor = state_factor(variable)
        constant = isinstance(factor, Variable) and factor.equation_order is None
        if constant or not depends_on_at_least_one_variable_or_time(factor):
            return latex_derivative(self._name(variable), order)
        # The equations are those of the variables, before introducing the states. If the
        # factor changes, `rate` in `variable.derive() << rate` is not the whole rate of
        # the variable, but (variable * factor)' / factor.
        name, factor_name = self._name(variable), self._name(factor)
        inverse = f"\\frac{{1}}{{{factor_name}}}"
        product = f"\\left({factor_name} \\cdot {name}\\right)"
        return f"{inverse} {latex_derivative(product, order)}"

    def yield_equations(self) -> Iterator[tuple[Latex, Latex]]:
        for der, eq in self.func.items():
            d = self._derivative(der.variable, der.order)
            eq = normalize_eq(eq, self.transform, base=self.system)
            yield d, eq


class Normalizer(dict):
    def __init__(self, func):
        self.func = func

    def get(self, key, default=None):
        if isinstance(key, Node):
            return self.func(key)
        return key


def normalize(expr, transform: dict[Real, str], base: Node) -> Latex:
    """LaTeX for a default value: an expression, a number or a pint quantity."""
    if expr is None:
        return "-"
    if isinstance(expr, pint.Quantity):
        magnitude = normalize(expr.magnitude, transform, base)
        units = f"{expr.units:~L}"
        return f"{magnitude}\\ {units}" if units else magnitude
    if isinstance(expr, Real):
        return normalize_eq(expr, transform, base)
    try:
        translated = translate(expr, liblatex)
    except ValueError:  # Values liblatex can't translate, such as arrays.
        return str(expr)
    return getattr(translated, "text", translated)


@translate.register
def translate_quantity(obj: pint.Quantity, libsl: ModuleType) -> Any:
    """LaTeX for quantities inside expressions; other backends are unchanged."""
    if libsl is not liblatex:
        return translate.dispatch(object)(obj, libsl)
    # A number times its units binds like a product (precedence of mul).
    return LatexExpr(normalize(obj, transform={}, base=None), precedence=1)


@translate.register
def translate_unit(obj: pint.Unit, libsl: ModuleType) -> Any:
    if libsl is not liblatex:
        return translate.dispatch(object)(obj, libsl)
    text = f"{obj:~L}"
    # Products of units bind like mul, powers like pow, single units are atoms.
    precedence = 1 if "\\cdot" in text else 3 if "^" in text else 100
    return LatexExpr(text, precedence=precedence)


def normalize_eq(eq, transform, base: Node) -> Latex:
    reps = {}
    real_transform = {key: Real(value) for key, value in transform.items()}
    for named in yield_named(eq):
        if isinstance(
            named, Independent | Constant | Parameter | Variable | Derivative
        ):
            reps[named] = real_transform.get(
                named, LatexExpr(name_to_latex(parent_path(named, base, named.name)))
            )
    eq = substitute(eq, reps)
    translated = translate(eq, liblatex)
    return getattr(translated, "text", translated)


def equation_blocks(
    equations: Iterable[tuple[Latex, Latex]],
    format: Literal["latex", "markdown"] = "latex",
) -> Latex:
    """Aligned equations, given as pairs of sides.

    Long equations are broken into lines, and long lists into several blocks.
    """
    equations = [(lhs, estimate_width(lhs), rhs) for lhs, rhs in equations]
    # Longer left sides go in their own line, to leave space for the right sides.
    max_lhs_width = PAGE_WIDTH / 4
    lhs_width = max((w for _, w, _ in equations if w <= max_lhs_width), default=0)
    rhs_width = PAGE_WIDTH - lhs_width - estimate_width("=")

    groups = []
    for lhs, width, rhs in equations:
        rhs, *rhs_end = break_lines(rhs, rhs_width)
        if width <= max_lhs_width:
            lines = [f"{lhs} &= {rhs}"]
        else:
            lines = [f"&{line}" for line in break_lines(lhs, rhs_width)]
            lines.append(f"&= {rhs}")
        lines.extend(f"&\\quad {line}" for line in rhs_end)
        groups.append(lines)
    return align_blocks(groups, format=format)


def align_blocks(
    groups: Iterable[Sequence[Latex]],
    format: Literal["latex", "markdown"] = "latex",
    spacing: Latex | None = None,
) -> Latex:
    """Blocks of lines aligned at their ``&``.

    Each group of lines is kept in the same block, if it fits.
    ``spacing`` is the extra vertical space between groups.
    """
    blocks = [[]]
    for lines in groups:
        for chunk in batched(lines, EQUATION_LINES):
            if sum(map(len, blocks[-1])) + len(chunk) > EQUATION_LINES:
                blocks.append([])
            blocks[-1].append(chunk)
    blocks = [chunks for chunks in blocks if len(chunks) > 0]

    if format == "latex":
        start, end = "{\\allowdisplaybreaks\n\\begin{align*}\n", "\n\\end{align*}}"
    else:
        # Markdown renderers only support display math between $$.
        start, end = "$$\n\\begin{aligned}\n", "\n\\end{aligned}\n$$"
    separator = "\\\\\n" if spacing is None else f"\\\\[{spacing}]\n"
    return "\n\n".join(
        start + separator.join(map("\\\\\n".join, chunks)) + end for chunks in blocks
    )


def latex_derivative(name: str, order: int, with_respect_to: str = "t") -> Latex:
    if order == 1:
        return f"\\frac{{d{name}}}{{d{with_respect_to}}}"
    return f"\\frac{{d^{order}{name}}}{{d{with_respect_to}^{order}}}"


def latex_equations(
    model: type[System],
    transform: dict | None = None,
    latex: ToLatex | None = None,
    format: Literal["latex", "markdown"] = "latex",
) -> Latex:
    if latex is None:
        transform = transform if transform is not None else {}
        latex = ToLatex(model, transform=transform)
    return equation_blocks(latex.yield_equations(), format=format)


def parameter_table(
    model: type[System],
    transform: dict | None = None,
    descriptions: dict | None = None,
    latex: ToLatex | None = None,
    format: Literal["latex", "markdown"] = "latex",
) -> Latex:
    if latex is None:
        transform = transform if transform is not None else {}
        latex = ToLatex(model, transform=transform, descriptions=descriptions)
    parameters = latex.yield_parameters()

    if latex.descriptions is not None:
        headers = ["Parameter", "Default", "Description"]
    else:
        headers = ["Parameter", "Default"]
    return make_latex_tables(rows=parameters, headers=headers, format=format)


def _is_comparison_trigger(event: Event) -> bool:
    from symbolite.abstract import Boolean

    return isinstance(event.trigger, Boolean)


def events_table(
    model: type[System],
    transform: dict | None = None,
    descriptions: dict | None = None,
    latex: ToLatex | None = None,
    format: Literal["latex", "markdown"] = "latex",
) -> Latex:
    """Table of the events of the model, or an empty string if it has none."""
    if latex is None:
        transform = transform if transform is not None else {}
        latex = ToLatex(model, transform=transform, descriptions=descriptions)
    events = list(latex.yield_events())
    if len(events) == 0:
        return ""
    headers = ["Event", "Trigger", "Changes"]
    return make_latex_tables(rows=events, headers=headers, format=format)


def variable_table(
    model: type[System],
    transform: dict | None = None,
    descriptions: dict | None = None,
    latex: ToLatex | None = None,
    format: Literal["latex", "markdown"] = "latex",
) -> Latex:
    if latex is None:
        transform = transform if transform is not None else {}
        latex = ToLatex(model, transform=transform, descriptions=descriptions)
    variables = latex.yield_variables()

    if latex.descriptions is not None:
        headers = ["Variable", "Default", "Derivative", "Description"]
    else:
        headers = ["Variable", "Default", "Derivative"]

    return make_latex_tables(rows=variables, headers=headers, format=format)


def make_latex_tables(
    rows: Iterable[Iterable[Latex]],
    headers: Sequence[Latex],
    format: Literal["latex", "markdown"] = "latex",
) -> Latex:
    """Tables that fit in a page: long values and long tables are split."""
    rows = [tuple(row) for row in rows]
    widths = column_widths(rows, PAGE_WIDTH - 12 * len(headers))

    tables = [[]]
    size = 0
    for row in rows:
        tables[-1].append([])
        cells = map(break_lines, row, widths)
        for line in zip_longest(*cells, fillvalue=""):
            height = max(map(estimate_height, line))
            if size > 0 and size + height > TABLE_LINES:
                tables.append([[]])
                size = 0
            tables[-1][-1].append(line)
            size += height

    result = [make_latex_table(table, headers, format) for table in tables]
    if format == "latex":
        result = [
            f"\\begin{{table}}[H]\n\\centering\n{table}\n\\end{{table}}"
            for table in result
        ]
    return "\n\n".join(result)


def column_widths(rows: Sequence[tuple[Latex, ...]], total: float) -> list[float]:
    """Give each column the width it needs, or an equal share if they do not fit."""
    needed = [max(map(estimate_width, column)) for column in zip(*rows)]
    widths = list(needed)
    by_width = sorted(range(len(needed)), key=needed.__getitem__)
    for n, i in enumerate(by_width):
        widths[i] = min(needed[i], total / (len(needed) - n))
        total -= widths[i]
    return widths


def make_latex_table(
    rows: Iterable[Sequence[Iterable[Latex]]],
    headers: Iterable[Latex],
    format: Literal["latex", "markdown"] = "latex",
) -> Latex:
    """Table of rows, each made of one or more lines."""
    environment = "tabular" if format == "latex" else "array"
    math_marker = "$" if format == "latex" else ""
    table = "\\begin{" + environment + "}{|"
    table += len(headers) * "c|"
    table += "}\n"
    table += "\\hline\n"
    for head in headers:
        table += head + " & "
    table = table[:-2]
    table += "\\\\ \n \\hline \\hline \n"
    for row in rows:
        for line in row:
            for element in line:
                table += math_marker + element + math_marker if element else ""
                table += " & "
            table = table[:-2] + "\\\\ \n"
        # A row can be empty if it was moved to the next table.
        if len(row) > 0:
            table += " \\hline \n"
    table += "\\end{" + environment + "}"
    return table


def make_model_report(
    model: type[System],
    report: TextIOWrapper | StringIO,
    transform: dict | None,
    descriptions: dict | None,
    standalone,
    replace_algebraics: bool,
    sections: Mapping[str, Callable[[System, ToLatex], str]],
    packages: Iterable[str],
):
    transform = transform if transform is not None else {}
    latex = ToLatex(
        system=model,
        transform=transform,
        descriptions=descriptions,
        replace_algebraics=replace_algebraics,
    )
    if standalone:
        report.write(
            """\\documentclass{article}

"""
        )
        for package in packages:
            report.write(f"\\usepackage{{{package}}}\n")
        report.write("\\usepackage[margin=2cm]{geometry}\n")
        report.write("""\\setcounter{secnumdepth}{0}

\\begin{document}
""")
    for title, writer in sections.items():
        content = writer(model, latex=latex)
        if content == "":
            continue
        report.write(f"\\subsection{{{title}}}" + "\n")
        report.write(content + "\n\n")
    if standalone:
        report.write("\\end{document}")

    return report


default_sections = {
    "Equations": latex_equations,
    "Variables": variable_table,
    "Parameters": parameter_table,
    "Events": events_table,
}
default_packages = ["amsmath", "float"]


def model_report(
    model: type[System],
    path: str | None = None,
    transform: dict | None = None,
    descriptions: dict | None = None,
    standalone: bool = True,
    replace_algebraics: bool = False,
    sections: Mapping[str, Callable[[System, ToLatex], str]] = default_sections,
    packages: Iterable[str] = default_packages,
) -> Latex | None:
    open_form = "w" if standalone else "a"
    if path is None:
        with StringIO("") as write_to:
            return make_model_report(
                model=model,
                report=write_to,
                transform=transform,
                descriptions=descriptions,
                standalone=standalone,
                replace_algebraics=replace_algebraics,
                sections=sections,
                packages=packages,
            ).getvalue()

    else:
        write_to = path
        with open(write_to, open_form, encoding="utf-8") as report:
            make_model_report(
                model=model,
                report=report,
                transform=transform,
                descriptions=descriptions,
                standalone=standalone,
                replace_algebraics=replace_algebraics,
                sections=sections,
                packages=packages,
            )
