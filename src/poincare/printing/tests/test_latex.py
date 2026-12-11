from symbolite import real

from ... import (
    Derivative,
    Independent,
    Parameter,
    System,
    Variable,
    assign,
    initial,
)
from ...units import ureg
from .._line_breaks import PAGE_WIDTH, estimate_width
from ..latex import (
    EQUATION_LINES,
    ToLatex,
    equation_blocks,
    make_latex_tables,
    model_report,
    parameter_table,
    variable_table,
)
from ..notebook_display import default_notebook_sections, notebook_report


class Oscillator(System):
    t = Independent()
    x: Variable = initial(default=1)
    vx: Derivative = x.derive(initial=0)
    phase: Parameter = assign(default=0)
    F: Parameter = assign(default=real.cos(t + phase))
    spring = vx.derive() << -x + F


# @mark.xfail(reason="Not updated to symbolite 1.0.0")
def test_model_report():
    output = model_report(Oscillator)
    assert "phase" in output


# @mark.xfail(reason="Not updated to symbolite 1.0.0")
def test_model_report_transform():
    output = model_report(Oscillator, transform={Oscillator.phase: "\\phi"})
    assert "\\phi" in output
    assert "phase" not in output


# @mark.xfail(reason="Not updated to symbolite 1.0.0")
def test_replace_algebraics():
    output = model_report(Oscillator, replace_algebraics=True)
    assert "+ F" not in output
    assert "+ \\cos" in output


def test_notebook_report():
    output = notebook_report(Oscillator, show=False)
    for title in default_notebook_sections:
        assert f"## {title}" in output
    assert "\\[" not in output
    assert "$$" in output


def test_notebook_report_sections():
    output = notebook_report(
        Oscillator,
        transform={Oscillator.phase: "\\phi"},
        sections={"Custom": lambda model, latex: latex.transform[model.phase]},
        level=3,
        show=False,
    )
    assert output == "### Custom\n\n\\phi"


class Decay(System):
    k: Parameter = assign(default=3 / ureg.s)
    f: Parameter = assign(default=2 * k)
    g: Parameter = assign(default=k + 1 / ureg.s)
    x: Variable = initial(default=2 * ureg.mol)
    vx: Derivative = x.derive(initial=0.5 * ureg.mol / ureg.s)
    eq = vx.derive() << -(f + g + k) * vx


def test_parameter_table_values():
    rows = dict(ToLatex(Decay, transform={Decay.k: "k_1"}).yield_parameters())
    assert rows["k_{1}"] == "3\\ \\frac{1}{\\mathrm{s}}"
    assert rows["f"] == "2 \\cdot k_{1}"
    assert rows["g"] == "k_{1} + 1\\ \\frac{1}{\\mathrm{s}}"


def test_variable_table_values():
    rows = {name: default for name, default, _ in ToLatex(Decay).yield_variables()}
    assert rows["x"] == "2\\ \\mathrm{mol}"
    assert rows["vx"] == "0.5\\ \\frac{\\mathrm{mol}}{\\mathrm{s}}"
    assert "Real#" not in variable_table(Decay) + parameter_table(Decay)


class AlgebraicDecay(System):
    x: Variable = initial(default=1)
    k: Parameter = assign(default=2)
    F: Parameter = assign(default=-k * x)
    eq = x.derive() << F


def test_parameter_table_algebraics():
    descriptions = {AlgebraicDecay.F: "decay flux"}
    rows = {
        row[0]: row[1:]
        for row in ToLatex(AlgebraicDecay, descriptions=descriptions).yield_parameters()
    }
    assert rows["F"] == ("-k \\cdot x", "\\text{decay flux}")
    assert "k" in rows


def test_parameter_table_algebraics_replaced():
    rows = dict(ToLatex(AlgebraicDecay, replace_algebraics=True).yield_parameters())
    assert "F" not in rows
    assert "k" in rows


def test_names_with_underscores():
    class Model(System):
        x_1: Variable = initial(default=1)
        a__b_c: Variable = initial(default=1)
        eq1 = x_1.derive() << -a__b_c
        eq2 = a__b_c.derive() << -x_1

    output = model_report(Model)
    assert "x_{1}" in output
    assert "\\mathrm{a\\_\\_b\\_c}" in output
    assert "a__b_c" not in output


def long_sum(x, k):
    return sum((k * (x + i) for i in range(1, 100)), k)


def test_long_equations_and_values_are_broken():
    class Model(System):
        x: Variable = initial(default=1)
        k: Parameter = assign(default=1)
        total: Parameter = assign(default=long_sum(x, k))
        eq = x.derive() << k * long_sum(x, k)

    lines = [x for x in model_report(Model).splitlines() if "&" in x]
    assert len(lines) > 20
    for line in lines:
        assert estimate_width(line.replace("&", "")) <= PAGE_WIDTH
        assert line.count("\\left") == line.count("\\right")


def test_long_lists_are_split():
    rows = [(f"x_{{{i}}}", "1") for i in range(200)]
    for format in ("latex", "markdown"):
        equations = equation_blocks(rows, format=format)
        assert equations.count("\\begin{align") == 200 / EQUATION_LINES
        tables = make_latex_tables(
            rows, headers=["Parameter", "Default"], format=format
        )
        assert tables.count("Parameter & Default") > 1
        for lhs, _ in rows:
            assert lhs in equations
            assert lhs in tables


def test_nested_piecewise():
    # The otherwise value of a piecewise is another piecewise: rows are split at the
    # separators of the outer cases only.
    class Model(System):
        t = Independent(default=0)
        x: Variable = initial(default=1)
        a: Parameter = assign(default=1)
        inner = real.piecewise((a, t > 2), 0)
        eq = x.derive() << a * real.piecewise((t, t < 1), inner) + long_sum(x, a)

    nested = (
        r"\begin{cases} 1 & \text{if } t < 1 \\"
        r" \begin{cases} 2 & \text{if } t > 2 \\ 0 & \text{otherwise} \end{cases}"
        r" & \text{otherwise} \end{cases}"
    )
    inner = r"\begin{cases} 2 & \text{if } t > 2 \\ 0 & \text{otherwise} \end{cases}"
    assert estimate_width(nested) > estimate_width(inner)
    output = model_report(Model)
    assert output.count(r"\begin{cases}") == output.count(r"\end{cases}") >= 2
