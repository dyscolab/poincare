"""Events at times known before integrating, and the use of odeint by LSODA."""

import numpy as np
import pint
import pytest
from pytest import mark
from symbolite import real

from .. import (
    Event,
    Independent,
    Parameter,
    Simulator,
    System,
    Variable,
    assign,
    initial,
    solvers,
)
from ..simulator import Backend

u = pint.get_application_registry()

SOLVER = solvers.LSODA(atol=1e-9, rtol=1e-9)


@pytest.fixture
def only_odeint(monkeypatch):
    def solve_ivp(*args, **kwargs):
        raise AssertionError("solve_ivp was used")

    monkeypatch.setattr(solvers, "solve_ivp", solve_ivp)


def has_fixed_times(model) -> bool:
    return Simulator(model).compiled.event_roots is not None


class Pulse(System):
    """x relaxes to F, which is 1 between t_on and t_on + width."""

    t = Independent(default=0)
    x: Variable = initial(default=0)
    F: Parameter = assign(default=0)
    t_on: Parameter = assign(default=1)
    width: Parameter = assign(default=2)
    eq = x.derive() << F - x
    on = Event(t > t_on, {F: 1})
    off = Event(t > t_on + width, {F: 0})


def pulse(t, t_on=1.0, width=2.0):
    end = 1 - np.exp(-width)
    on = 1 - np.exp(-(t - t_on))
    off = end * np.exp(-(t - t_on - width))
    return np.select([t <= t_on, t <= t_on + width], [0, on], off)


@mark.parametrize("t_on", [1, 0.1, 1 / 3])
@mark.parametrize("backend", Backend.__args__)
def test_pulse(only_odeint, backend, t_on):
    t = np.linspace(0, 5, 11)
    ds = (
        Simulator(Pulse, backend=backend)
        .with_solver(SOLVER)
        .with_values({Pulse.t_on: t_on})
        .solve(save_at=t)
    )
    np.testing.assert_allclose(ds.x, pulse(ds.time.values, t_on), atol=1e-7)
    assert np.all(np.diff(ds.time) > 0)
    assert np.all(np.isin(t, ds.time))
    np.testing.assert_allclose(ds.attrs["events"]["on"], [t_on])
    np.testing.assert_allclose(ds.attrs["events"]["off"], [t_on + 2])


@mark.parametrize("solver", solvers.__all__)
def test_same_result_as_the_other_solvers(solver):
    save_at = np.linspace(0, 5, 11)
    sim = Simulator(Pulse).with_solver(getattr(solvers, solver)(atol=1e-9, rtol=1e-9))
    ds = sim.solve(save_at=save_at, event_times=False)
    np.testing.assert_array_equal(ds.time, save_at)
    np.testing.assert_allclose(ds.x, pulse(save_at), atol=1e-6)


class PiecewisePulse(System):
    t = Independent(default=0 * u.s)
    x: Variable = initial(default=0 * u.m)
    rate: Parameter = assign(default=3 * u.m / u.s)
    eq = x.derive() << real.where(
        (t > 500 * u.ms) & (2 * t < 2 * u.s), rate, 0 * u.m / u.s
    )


@mark.parametrize("backend", Backend.__args__)
def test_piecewise_with_units(only_odeint, backend):
    t = np.array([0, 0.5, 0.75, 1, 2])
    ds = (
        Simulator(PiecewisePulse, backend=backend)
        .with_solver(SOLVER)
        .solve(save_at=t * u.s)
    )
    np.testing.assert_allclose(
        ds.x.pint.to("m").pint.magnitude, [0, 0, 0.75, 1.5, 1.5], atol=1e-7
    )


def test_condition_at_the_initial_time(only_odeint):
    class Start(System):
        t = Independent(default=0)
        x: Variable = initial(default=0)
        eq = x.derive() << real.where(t > 0, 1, 10)

    ds = Simulator(Start).with_solver(SOLVER).solve(save_at=[0, 1, 2])
    np.testing.assert_allclose(ds.x, [0, 1, 2], atol=1e-7)


def test_narrow_window_is_not_missed(only_odeint):
    class Narrow(System):
        t = Independent(default=0)
        x: Variable = initial(default=0)
        eq = x.derive() << 0
        inside = Event((t > 50) & (t < 50.01), {x: x + 1})

    ds = Simulator(Narrow).solve(save_at=[0, 100])
    np.testing.assert_allclose(ds.attrs["events"]["inside"], [50])
    assert ds.x[-1] == 1


def test_does_not_step_past_a_switch(only_odeint):
    # The branch before the switch is undefined after it.
    class Domain(System):
        t = Independent(default=0)
        x: Variable = initial(default=0)
        eq = x.derive() << -real.piecewise((real.sqrt(1 - t), t < 1), 0)

    with np.errstate(invalid="ignore"):  # the unused branch is evaluated too
        ds = (
            Simulator(Domain)
            .with_solver(solvers.LSODA(atol=1e-7, rtol=1e-7))
            .solve(save_at=[0, 0.5, 2])
        )
    expected = [0, -2 / 3 * (1 - 0.5**1.5), -2 / 3]
    np.testing.assert_allclose(ds.x, expected, atol=1e-5)


def test_simultaneous_changes(only_odeint):
    class Swap(System):
        t = Independent(default=0)
        x: Variable = initial(default=1)
        y: Variable = initial(default=2)
        eq_x = x.derive() << 0
        eq_y = y.derive() << 0
        # 0.1 + 0.2 and 0.3 differ in the last digit: they are the same time.
        a = Event(t > 0.1 + 0.2, {x: y})
        b = Event(t > 0.3, {y: x})

    ds = Simulator(Swap).solve(save_at=[0, 1])
    assert (ds.x[-1], ds.y[-1]) == (2, 1)

    class Conflict(System):
        t = Independent(default=0)
        x: Variable = initial(default=1)
        eq_x = x.derive() << 0
        a = Event(t > 1, {x: 2})
        b = Event(t > 1, {x: 3})

    with pytest.raises(ValueError, match="Events: a, b"):
        Simulator(Conflict).solve(save_at=[0, 2])


@mark.parametrize("changes", [False, True])
def test_terminal(only_odeint, changes):
    class Stops(System):
        t = Independent(default=0)
        x: Variable = initial(default=0)
        eq = x.derive() << 1
        stop = Event(t > 1.5, {x: 5} if changes else {}, terminal=True)

    ds = Simulator(Stops).with_solver(SOLVER).solve(save_at=[0, 1, 2, 3])
    last = [1.5, 5] if changes else [1.5]
    np.testing.assert_allclose(ds.x, [0, 1, *last], atol=1e-7)
    np.testing.assert_allclose(ds.time[-1], 1.5)


def test_very_short_times(only_odeint):
    class Fast(System):
        t = Independent(default=0)
        x: Variable = initial(default=0)
        eq = x.derive() << 1e13
        a = Event(t > 1e-14, {x: 0})
        b = Event(t > 2e-14, {x: 0})

    ds = Simulator(Fast).with_solver(SOLVER).solve(save_at=[0, 5e-14])
    np.testing.assert_allclose(ds.x[-1], 0.3, rtol=1e-6)


class Wave(System):
    x: Variable = initial(default=1)
    v: Variable = initial(default=0)
    eq_x = x.derive() << v
    eq_v = v.derive() << -x


class WaveWithEvent(System):
    t = Independent(default=0)
    x: Variable = initial(default=1)
    v: Variable = initial(default=0)
    eq_x = x.derive() << v
    eq_v = v.derive() << -x
    same = Event(t > 10, {v: v})


@mark.parametrize("model", [Wave, WaveWithEvent])
@mark.parametrize("start", [0, 5, -3])
def test_odeint_with_few_points_and_any_start(only_odeint, model, start):
    # The default limit of steps of odeint is not enough.
    save_at = [start, start + 500]
    ds = Simulator(model).with_solver(SOLVER).solve(save_at=save_at, event_times=False)
    np.testing.assert_array_equal(ds.time, save_at)
    np.testing.assert_allclose(ds.x, [1, np.cos(500)], atol=1e-4)


@mark.parametrize("implementation", [None, "odeint"])
@mark.parametrize("model", [Wave, WaveWithEvent])
def test_odeint_raises_when_it_stops(monkeypatch, model, implementation):
    monkeypatch.setattr(solvers, "_ODEINT_MAX_STEPS", 500)
    sim = Simulator(model).with_solver(
        solvers.LSODA(atol=1e-9, rtol=1e-9, implementation=implementation)
    )
    with pytest.raises(RuntimeError, match="add more points to save_at.*BDF"):
        sim.solve(save_at=[0, 500])
    ds = sim.solve(save_at=np.linspace(0, 500, 501), event_times=False)
    np.testing.assert_allclose(ds.x[-1], np.cos(500), atol=1e-4)


@pytest.mark.filterwarnings("ignore:overflow")
def test_diverging_solution_raises():
    class Diverges(System):
        x: Variable = initial(default=1)
        eq = x.derive() << x**2

    with pytest.raises(RuntimeError, match="diverge"):
        Simulator(Diverges).solve(save_at=[0, 0.5, 2])


def test_single_point():
    ds = Simulator(Wave).solve(save_at=[3])
    np.testing.assert_array_equal(ds.x, [1])


@mark.parametrize("model", [Wave, WaveWithEvent])
def test_point_within_rounding_of_the_start(only_odeint, model):
    start = 3e-8
    save_at = [start, np.nextafter(start, 1), 1]
    ds = Simulator(model).with_solver(SOLVER).solve(save_at=save_at)
    np.testing.assert_array_equal(ds.time, save_at)
    np.testing.assert_allclose(ds.x, [1, 1, np.cos(1 - start)], atol=1e-7)


@mark.parametrize("solver", solvers.__all__)
def test_every_solver_skips_the_root_search(monkeypatch, solver):
    def solve_ivp(*args, **kwargs):
        raise AssertionError("scipy_events was used")

    monkeypatch.setattr(solvers, "solve_ivp", solve_ivp)
    options = {"implementation": "LSODA"} if solver == "LSODA" else {}
    sim = Simulator(Pulse).with_solver(
        # first_step is longer than the last segment.
        getattr(solvers, solver)(atol=1e-9, rtol=1e-9, first_step=0.5, **options)
    )
    ds = sim.solve(save_at=[0, 2, 3.25])
    np.testing.assert_allclose(ds.x, pulse(ds.time.values), atol=1e-6)
    # Without save_at, the output has the steps of the solver.
    ds = sim.solve(t_span=(0, 3.25))
    assert np.all(np.diff(ds.time) > 0)
    assert ds.time[-1] == 3.25
    np.testing.assert_allclose(ds.x, pulse(ds.time.values), atol=1e-6)


def test_explicit_odeint_implementation(only_odeint):
    sim = Simulator(Pulse).with_solver(
        solvers.LSODA(atol=1e-9, rtol=1e-9, implementation="odeint")
    )
    ds = sim.solve(save_at=[0, 2, 5])
    np.testing.assert_allclose(ds.x, pulse(ds.time.values), atol=1e-7)


def test_times_that_are_not_fixed():
    assert has_fixed_times(Pulse)

    class State(System):
        t = Independent(default=0)
        x: Variable = initial(default=0)
        eq = x.derive() << real.where(x > 1, 1, 2)
        a = Event(t > 1, {x: 0})

    class Moves(System):
        """Each event schedules the next one."""

        t = Independent(default=0)
        x: Variable = initial(default=0)
        t_next: Parameter = assign(default=1)
        eq = x.derive() << 0
        a = Event(t > t_next, {t_next: t_next + 1, x: x + 1}, frozen=True)

    class NotLinear(System):
        t = Independent(default=0)
        x: Variable = initial(default=0)
        eq = x.derive() << 0
        a = Event(real.sin(t) > 0.5, {x: x + 1})

    for model in (State, Moves, NotLinear):
        assert not has_fixed_times(model)
    ds = Simulator(Moves).with_solver(SOLVER).solve(save_at=np.linspace(0, 3.5, 36))
    np.testing.assert_allclose(ds.attrs["events"]["a"], [1, 2, 3])
    assert ds.x[-1] == 3
