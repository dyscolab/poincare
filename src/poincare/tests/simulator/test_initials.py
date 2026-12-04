import math
from fractions import Fraction

import numpy as np
import pint
from pytest import approx, mark, raises
from symbolite import Real, real

from ...simulator import Simulator
from ...types import (
    Constant,
    Derivative,
    Independent,
    Number,
    Parameter,
    System,
    Variable,
    assign,
    initial,
)


class Model(System):
    k0 = Constant(default=0)
    k1 = Constant(default=k0)
    k2 = Constant(default=k1)
    k3 = Constant(default=k1 + k2)
    k4 = Constant(default=2 * k1)
    p = Parameter(default=k3 + 1)
    x = Variable(initial=k3 + k4)
    eq = x.derive() << p * x


def assert_initials(
    system: System | type[System],
    values: dict[Constant | Parameter | Variable | Derivative, Number | Real],
    *,
    expected_parameters: dict[Parameter, float],
    expected_variables: dict[Variable, float],
):
    sim = Simulator(system)
    problem = sim.with_values(values).create_problem()
    assert dict(zip(sim.compiled.parameters, problem.p)) == expected_parameters
    assert dict(zip(sim.compiled.variables, problem.y)) == expected_variables


def test_default_initials():
    assert_initials(
        Model,
        values={},
        expected_parameters={Model.p: 1},
        expected_variables={Model.x: 0},
    )


def test_override_initials():
    assert_initials(
        Model,
        values={Model.k3: 1},
        expected_parameters={Model.p: 2},
        expected_variables={Model.x: 1},
    )
    assert_initials(
        Model,
        values={Model.k2: 1},
        expected_parameters={Model.p: 2},
        expected_variables={
            Model.x: 1,
        },
    )
    assert_initials(
        Model,
        values={Model.k1: 1},
        expected_parameters={Model.p: 3},
        expected_variables={
            Model.x: 4,
        },
    )
    assert_initials(
        Model,
        values={Model.k0: 1},
        expected_parameters={Model.p: 3},
        expected_variables={
            Model.x: 4,
        },
    )
    assert_initials(
        Model,
        values={Model.k0: 1, Model.k2: 2},
        expected_parameters={Model.p: 4},
        expected_variables={
            Model.x: 5,
        },
    )


def test_override_with_constants():
    assert_initials(
        Model,
        values={Model.k0: 2, Model.k1: 1, Model.k2: Model.k0},
        expected_parameters={Model.p: 4},
        expected_variables={Model.x: 5},
    )


def test_cyclic_initials():
    with raises(ValueError, match="Cyclic"):
        Simulator(Model).with_values({Model.k0: Model.k2}).create_problem()


@mark.xfail(
    reason="Behaviour not expected anymore, variable is know converted to parameter"
)
def test_variable_as_parameter():
    """Variable used in equation but without its own rate equation is a Parameter."""

    class Model(System):
        x = Variable(initial=1)
        T = Variable(initial=2)
        eq = x.derive() << -x / T

    assert_initials(
        Model,
        values={Model.x: 1, Model.T: 2},
        expected_parameters={Model.T: 2},
        expected_variables={Model.x: 1},
    )


def test_time_dependent_parameter_outside_rate_equations():
    class Model(System):
        t = Independent()
        c = Constant(default=0)
        k = Parameter(default=c * t)
        x = Variable(initial=0)
        eq = x.derive() << -x

    Simulator(Model)


def test_none_initial_variable():
    class Model(System):
        x: Variable = initial()
        eq = x.derive() << -x

    sim = Simulator(Model)
    with raises(TypeError, match="Missing initial value"):
        sim.solve(save_at=[0, 1])

    with raises(TypeError, match="Missing initial value"):
        sim.create_problem()

    res = sim.with_values({Model.x: 1.0}).solve(save_at=[0, 1])
    assert res["x"].values[0] == 1.0


def test_none_initial_parameter():
    class Model(System):
        x: Variable = initial(default=1.0)
        p: Parameter = assign()
        eq = x.derive() << -p * x

    sim = Simulator(Model)
    with raises(TypeError, match="Missing initial value"):
        sim.solve(save_at=[0, 1])

    with raises(TypeError, match="Missing initial value"):
        sim.create_problem()

    res = sim.with_values({Model.p: 2.0}).solve(save_at=[0, 1])
    assert res["x"].values[0] == 1.0


def test_none_initial_derivative():
    class Model(System):
        x: Variable = initial(default=1.0)
        v: Derivative = x.derive(initial=None)
        eq = v.derive() << -x

    sim = Simulator(Model)
    with raises(TypeError, match="Missing initial value"):
        sim.solve(save_at=[0, 1])

    res = sim.with_values({Model.x.derive(): 0.0}).solve(save_at=[0, 1])
    assert res["x"].values[0] == 1.0


def test_none_initial_dependent():
    class Model(System):
        c: Constant = assign(default=None, constant=True)
        x: Variable = initial(default=2 * c)
        eq = x.derive() << -x

    sim = Simulator(Model)
    with raises(TypeError, match="Missing initial value"):
        sim.solve(save_at=[0, 1])

    res = sim.with_values({Model.c: 1.0}).solve(save_at=[0, 1])
    assert res["x"].values[0] == 2.0


def test_unused_components_without_value():
    """Components that no equation, initial value or output uses need no value."""

    class Model(System):
        x: Variable = initial(default=1.0)
        k: Parameter = assign(default=2.0)
        unused: Parameter = assign()
        depends_on_unused: Parameter = assign(default=2 * unused)
        no_equation: Variable = initial()
        eq = x.derive() << -k * x

    t = np.linspace(0, 1, 5)
    res = Simulator(Model).solve(save_at=t)
    np.testing.assert_allclose(res["x"].values, np.exp(-2 * t), rtol=1e-3)


def test_missing_values_listed_together():
    class Model(System):
        x: Variable = initial()
        y: Variable = initial(default=1.0)
        p: Parameter = assign()
        q: Parameter = assign()
        unused: Parameter = assign()
        eq_x = x.derive() << -p * x
        eq_y = y.derive() << -q * y

    sim = Simulator(Model)
    with raises(TypeError, match="Missing initial value for p, q, x\\. "):
        sim.create_problem()

    res = sim.with_values({Model.x: 1.0, Model.p: 1.0, Model.q: 1.0}).solve(
        save_at=[0, 1]
    )
    assert res["x"].values[0] == 1.0


def test_missing_value_in_time_dependent_parameter():
    class Model(System):
        t = Independent()
        a: Parameter = assign()
        k: Parameter = assign(default=a * t)
        x: Variable = initial(default=1.0)
        eq = x.derive() << -k * x

    with raises(TypeError, match="Missing initial value for a\\. "):
        Simulator(Model).create_problem()


def test_change_initial_that_depends_on_variable():
    class Model(System):
        y: Variable = initial(default=1.0)
        x: Variable = initial(default=2 * y)
        k: Parameter = assign(default=3 * y)
        c: Parameter = assign(default=1.0)
        eq_y = y.derive() << -c * y
        eq_x = x.derive() << k

    sim = Simulator(Model)

    def initials(values):
        problem = sim.with_values(values).create_problem()
        return dict(zip(map(str, sim.compiled.variables), problem.y))

    assert initials({}) == {"x": 2, "y": 1}
    assert initials({Model.y: 5.0}) == {"x": 10, "y": 5}
    assert initials({Model.x: 7.0}) == {"x": 7, "y": 1}
    assert initials({Model.x: 7.0, Model.y: 3 * Model.x}) == {"x": 7, "y": 21}

    # Time-dependent parameters are compiled into the equations.
    for values in ({Model.k: 5.0}, {Model.c: 2 * Model.y}):
        with raises(ValueError, match="must recompile"):
            initials(values)


def test_change_initial_with_units_that_depends_on_component():
    u = pint.get_application_registry()

    class Model(System):
        a: Constant = assign(default=1.0 * u.m, constant=True)
        y: Variable = initial(default=1.0 * u.m)
        x: Variable = initial(default=2 * y)
        z: Variable = initial(default=2 * a)
        eq_y = y.derive() << -y / (1 * u.s)
        eq_x = x.derive() << -x / (1 * u.s)
        eq_z = z.derive() << -z / (1 * u.s)

    sim = Simulator(Model)
    for k in (Model.x, Model.z):
        problem = sim.with_values({k: 700.0 * u.cm}).create_problem()
        assert problem.y[sim.compiled.variables.index(k)] == 7
        for wrong in (7.0, 7.0 * u.s):
            with raises(pint.DimensionalityError):
                sim.with_values({k: wrong}).create_problem()


def test_default_expression_without_components():
    class Model(System):
        x: Variable = initial(default=3 * real.exp(0.0))
        p: Parameter = assign(default=2 * real.exp(0.0))
        unused: Parameter = assign()
        eq = x.derive() << -p * x

    sim = Simulator(Model).with_transform({"x": Model.x})
    problem = sim.create_problem()
    assert problem.y == [3]
    assert problem.p == [2]


def test_numpy_types_in_initial():
    class Model(System):
        x: Variable = initial(default=0)
        k: Parameter = assign(default=0)

        eq = x.derive() << k

    sim = Simulator(Model)

    sim.with_values({Model.k: np.int64(1)}).solve(t_span=(0, 1))


@mark.parametrize(
    "value,expression,expected",
    [
        (-3, lambda n: 10**n, 1e-3),
        (30, lambda n: real.pow(10, n), 1e30),
        (Fraction(1, 2), real.exp, math.exp(0.5)),
    ],
)
def test_exact_numbers_are_evaluated_as_floats(value, expression, expected):
    class Model(System):
        n: Parameter = assign(default=value)
        x: Variable = initial(default=expression(n))
        eq = x.derive() << -x

    assert Simulator(Model).create_problem().y == approx([expected])


def test_unused_component_that_cannot_be_evaluated():
    class Model(System):
        x: Variable = initial(default=1)
        zero: Parameter = assign(default=0)
        unused: Parameter = assign(default=1 / zero)
        eq = x.derive() << -x

    sim = Simulator(Model)
    sim.create_problem()
    with raises(ZeroDivisionError):
        sim.with_transform({"unused": Model.unused}).create_problem()


def test_equations_undefined_at_the_initial_values():
    class Model(System):
        x: Variable = initial(default=0)
        y: Variable = initial(default=0)
        eq_x = x.derive() << x / (x + y)
        eq_y = y.derive() << -y

    sim = Simulator(Model)
    with raises(ValueError, match="equations of x are undefined"):
        sim.solve(save_at=[0, 1])
    sim.with_values({Model.x: 1}).solve(save_at=[0, 1])
