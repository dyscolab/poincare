"""Variables whose state, which the solver integrates, is the variable times a factor."""

import numpy as np
import pint
from pytest import fixture, mark, raises

from poincare import (
    Event,
    Independent,
    Parameter,
    Simulator,
    SteadyState,
    System,
    Variable,
    assign,
    initial,
    solvers,
)
from poincare.printing.latex import latex_equations
from poincare.types import state_factor

u = pint.get_application_registry()
TIMES = np.linspace(0, 2, 5)
SOLVER = solvers.LSODA(rtol=1e-10, atol=1e-10)


class Density(Variable):
    """Its state is the density times the variable or parameter 'size' next to it."""


@state_factor.register
def state_factor_density(variable: Density):
    return variable.parent.size


class Growing(System):
    """x is diluted as size = 2 + t grows, and x * size grows at the rate size * k."""

    size: Variable = initial(default=2)
    k: Parameter = assign(default=0)
    x: Density = Density(initial=3)
    growth = size.derive() << 1
    production = x.derive() << k


def solve(model, transform=None, values=None, **kwargs):
    return (
        Simulator(model, **kwargs)
        .with_solver(SOLVER)
        .with_values(values or {})
        .with_transform(transform)
        .solve(save_at=TIMES)
    )


@mark.parametrize("backend", ["numpy", "numba"])
def test_state_is_conserved(backend):
    ds = solve(Growing, backend=backend)
    np.testing.assert_allclose(ds["x"], 6 / (2 + ds.time))


def test_equation_and_values():
    ds = solve(Growing, values={Growing.k: 1, Growing.size: 4, Growing.x: 5})
    size = 4 + ds.time
    integral = 4 * ds.time + ds.time**2 / 2
    np.testing.assert_allclose(ds["x"], (20 + integral) / size)


def test_transform_uses_the_variable():
    x, size = Growing.x, Growing.size
    ds = solve(Growing, {"x": x, "state": x * size, "f": x**2 / (1 + x)})
    expected = 6 / (2 + ds.time)
    np.testing.assert_allclose(ds["x"], expected)
    np.testing.assert_allclose(ds["state"], 6)
    np.testing.assert_allclose(ds["f"], expected**2 / (1 + expected))


def test_variable_without_equation():
    class Model(System):
        size: Variable = initial(default=2)
        x: Density = Density(initial=3)
        growth = size.derive() << 1

    np.testing.assert_allclose(solve(Model)["x"], 6 / (2 + TIMES))


def test_events_use_the_factor_before_them():
    class Model(System):
        t: Independent = Independent()
        size: Parameter = assign(default=2)
        x: Density = Density(initial=3)
        decay = x.derive() << 0
        change = Event(t > 0.9, {size: 4})
        both = Event(t > 1.9, {size: 2, x: 1})

    ds = solve(Model, {"x": Model.x, "size": Model.size})
    before, middle, after = (ds["x"].sel(time=t) for t in (0.5, 1.5, 2))
    np.testing.assert_allclose([before, middle, after], [3, 1.5, 2])


def test_higher_order_equations_are_not_supported():
    class Model(System):
        size: Parameter = assign(default=2)
        x: Density = Density(initial=1)
        v = x.derive(initial=0)
        eq = v.derive() << -x

    with raises(NotImplementedError, match="order 2"):
        Simulator(Model)


@mark.parametrize("solver", [solvers.LSODA, solvers.RK45, solvers.Radau])
def test_accuracy_does_not_depend_on_the_factor(solver):
    def model(value):
        class Model(System):
            size: Parameter = assign(default=value)
            x: Density = Density(initial=1)
            decay = x.derive() << -(x**2)

        sim = Simulator(Model).with_solver(solver(rtol=1e-8, atol=1e-8))
        return sim.solve(save_at=TIMES)["x"]

    np.testing.assert_allclose(model(1e-15), 1 / (1 + TIMES), rtol=1e-6)


def test_steady_state():
    class Model(System):
        size: Parameter = assign(default=1e-9)
        k: Parameter = assign(default=2)
        x: Density = Density(initial=1)
        eq = x.derive() << k - x

    sim = Simulator(Model).with_solver(SOLVER)
    np.testing.assert_allclose(SteadyState().solve(sim)["x"], 2, rtol=1e-6)


def test_report():
    assert (
        "\\frac{1}{size} \\frac{d\\left(size \\cdot x\\right)}{dt}"
        in latex_equations(Growing).replace("\\mathrm{size}", "size")
    )


def test_derivative_in_another_equation():
    """It is the total rate of the variable, with its dilution."""

    class Model(System):
        size: Variable = initial(default=1)
        x: Density = Density(initial=1)
        y: Variable = initial(default=1)
        dx = x.derive()
        growth = size.derive() << 1
        production = dx << 2
        copy = y.derive() << dx

    ds = solve(Model)
    np.testing.assert_allclose(ds["y"], ds["x"], atol=1e-8)


def test_circular_factor():
    class Model(System):
        k: Parameter = assign(default=1)
        x: Density = Density(initial=1)
        size: Parameter = assign(default=k * x)

    with raises(ValueError, match="circular definition: (x -> size|size -> x)"):
        Simulator(Model)


def test_added_events():
    t = Independent()

    class Model(System):
        time = t
        size: Parameter = assign(default=2)
        x: Density = Density(initial=3)
        decay = x.derive() << 0

    change = Event(Model.time > 0.9, {Model.size: 4, Model.x: Model.x + 1})
    sim = Simulator(Model).with_solver(SOLVER)
    ds = sim.with_events([change]).solve(save_at=np.array([0, 2]))
    np.testing.assert_allclose(ds["x"][-1], 4 * 2 / 4)
    assert sim.used_variables == [Model.x]


def test_variable_with_an_initial_value_that_changes():
    """Without an equation, a variable keeps its initial value."""

    class Model(System):
        x: Variable = initial(default=1)
        y: Variable = initial(default=2 * x)
        eq = x.derive() << 1

    ds = solve(Model, {"x": Model.x, "y": Model.y})
    np.testing.assert_allclose(ds["x"], 1 + TIMES)
    np.testing.assert_allclose(ds["y"], 2)


class Units(System):
    t: Independent = Independent(default=0 * u.s)
    x: Variable = initial(default=1 * u.nM)
    n: Variable = initial(default=1 * u.fmol)
    eq_x = x.derive() << -x / (1 * u.s)
    eq_n = n.derive() << -n / (1 * u.s)


@fixture
def simulator():
    return Simulator(Units).with_solver(solvers.LSODA(rtol=1e-3, atol=1e-6))


def test_tolerances_with_units(simulator):
    nM, fmol = 1e-6, 1e-15  # base units
    problem = simulator.create_problem()

    def atol(value):
        solver = simulator.with_tolerances(atol=value)._solver_for(problem)
        return dict(zip(map(str, simulator.used_variables), solver.atol))

    # A quantity is for the variables with its units. The others keep the solver's.
    result = atol(1e-3 * u.nM)
    np.testing.assert_allclose([result["x"], result["n"]], [1e-3 * nM, 1e-6])
    result = atol({Units.x: 1 * u.pM, Units.n: 1 * u.amol})
    np.testing.assert_allclose([result["x"], result["n"]], [1e-3 * nM, 1e-3 * fmol])
    # The variables that are not in the mapping also keep the solver's.
    result = atol({Units.n: 1 * u.amol})
    np.testing.assert_allclose([result["x"], result["n"]], [1e-6, 1e-3 * fmol])

    with raises(ValueError, match="no variable has units"):
        atol(1 * u.m)
    for value in (1 * u.fmol, 1e-9):
        with raises(ValueError, match="atol of x.* other units"):
            atol({Units.x: value})
    with raises(TypeError, match="variables as keys"):
        atol({"x": 1 * u.nM})

    class Other(System):
        b: Variable = initial(default=1)

    with raises(ValueError, match="b is not a variable that the solver integrates"):
        atol({Other.b: 1})
    with raises(TypeError, match="mapping from variables"):
        atol([1 * u.nM, 1 * u.fmol])


def test_with_tolerances(simulator):
    times = TIMES * u.s

    def error(sim):
        n = sim.solve(save_at=times)["n"].pint.to("fmol").pint.dequantify()
        return float(np.abs(n - np.exp(-TIMES)).max())

    # 1 fmol is well below the default tolerance of 1e-6 mol.
    assert error(simulator) > 1e-3
    tight = simulator.with_tolerances(
        rtol=1e-9, atol={Units.x: 1e-6 * u.nM, Units.n: 1e-9 * u.fmol}
    )
    assert error(tight) < 1e-7
    assert error(simulator) > 1e-3  # it is not changed
    # A tolerance that is not given keeps its value.
    assert tight.with_tolerances(rtol=1e-8)._solver_for().rtol == 1e-8
    np.testing.assert_allclose(
        tight.with_tolerances(rtol=1e-8)._solver_for().atol, tight._solver_for().atol
    )
    with raises(TypeError, match="rtol and/or atol"):
        simulator.with_tolerances()


@mark.parametrize("solver", solvers.__all__)
def test_tolerances_for_every_solver(solver):
    if solver not in ("LSODA", "RK23", "RK45", "DOP853", "Radau", "BDF"):
        return
    sim = Simulator(Units).with_solver(getattr(solvers, solver)())
    sim = sim.with_tolerances(
        rtol=1e-7, atol={Units.x: 1e-6 * u.nM, Units.n: 1e-6 * u.fmol}
    )
    ds = sim.solve(save_at=TIMES * u.s)
    n = ds["n"].pint.to("fmol").pint.dequantify()
    np.testing.assert_allclose(n, np.exp(-TIMES), rtol=1e-4)
