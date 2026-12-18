from dataclasses import replace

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
    model_report,
    solvers,
)
from ..simulator import Backend
from ..units import select_quantity

u = pint.get_application_registry()

SOLVER = solvers.LSODA(atol=1e-9, rtol=1e-9)


class TimeSwitch(System):
    t = Independent(default=0)
    x: Variable = initial(default=0)
    eq = x.derive() << real.piecewise((1, t < 1), -1)


@mark.parametrize("lock", [True, False])
@mark.parametrize("backend", Backend.__args__)
def test_time_condition(backend, lock):
    t = np.linspace(0, 2, 9)
    ds = (
        Simulator(TimeSwitch, backend=backend, lock_conditions=lock)
        .with_solver(SOLVER)
        .solve(save_at=t)
    )
    np.testing.assert_allclose(ds.x, np.where(t < 1, t, 2 - t), atol=1e-6)


class StateSwitch(System):
    x: Variable = initial(default=0)
    slow: Parameter = assign(default=0.5)
    eq = x.derive() << real.where(x < 1, 1, slow)


def state_switch_solution(t, x0):
    t1 = max(1 - x0, 0)
    below = x0 + t
    above = np.maximum(x0, 1) + 0.5 * (t - t1)
    return np.where(t < t1, below, above)


@mark.parametrize("x0", [0.0, 2.0])
@mark.parametrize("lock", [True, False])
@mark.parametrize("backend", Backend.__args__)
def test_state_condition(backend, lock, x0):
    t = np.linspace(0, 3, 13)
    ds = (
        Simulator(StateSwitch, backend=backend, lock_conditions=lock)
        .with_solver(SOLVER)
        .with_values({StateSwitch.x: x0})
        .solve(save_at=t)
    )
    np.testing.assert_allclose(ds.x, state_switch_solution(t, x0), atol=1e-5)


def test_locking_needs_fewer_evaluations():
    def count_evaluations(lock):
        sim = Simulator(StateSwitch, lock_conditions=lock).with_solver(
            solvers.RK45(atol=1e-10, rtol=1e-10)
        )
        calls = 0
        rhs = sim.compiled.func

        def counting(*args):
            nonlocal calls
            calls += 1
            return rhs(*args)

        sim.compiled = replace(sim.compiled, func=counting)
        sim.solve(save_at=np.linspace(0, 3, 4))
        return calls

    assert count_evaluations(lock=True) < count_evaluations(lock=False)


class ResetAcross(System):
    t = Independent(default=0)
    x: Variable = initial(default=0)
    eq = x.derive() << real.where(x < 1, 1, 2)
    up = Event(t > 0.5, {x: 3})
    down = Event(t > 1, {x: 0})


def test_modes_are_recomputed_after_changes():
    # The resets move x across 1 without a crossing.
    ds = Simulator(ResetAcross).with_solver(SOLVER).solve(save_at=[0, 0.75, 1.5])
    np.testing.assert_allclose(ds.x.sel(time=0.75), 3 + 2 * 0.25)
    np.testing.assert_allclose(ds.x.sel(time=1.5), 0.5)


class Valve(System):
    x: Variable = initial(default=0)
    x0: Parameter = assign(default=1)
    k: Parameter = assign(default=2)
    inflow: Parameter = assign(default=real.where(x < x0, k, 0))
    eq = x.derive() << inflow - 0.1 * x


def test_sliding_mode_raises():
    # Above x0 the flow points down, and below it up.
    with pytest.raises(RuntimeError, match="_mode_0"):
        Simulator(Valve).solve(save_at=np.linspace(0, 5, 3))


class Oscillator(System):
    t = Independent(default=0)
    x: Variable = initial(default=1)
    v: Variable = initial(default=0)
    k: Parameter = assign(default=1)
    x0: Parameter = assign(default=0.5)
    t_on: Parameter = assign(default=2)
    t_kick: Parameter = assign(default=5)
    F: Parameter = assign(default=0)
    F_wall: Parameter = assign(default=real.piecewise((0, x < x0), k * (x - x0) ** 2))

    eq_x = x.derive() << v
    eq_v = v.derive() << -F - F_wall
    on = Event(t > t_on, {F: k * x**2})
    kick = Event(t > t_kick, {F: x**2}, frozen=True)


def oscillator(values=None):
    sim = (
        Simulator(Oscillator)
        .with_solver(SOLVER)
        .with_transform(
            {"x": Oscillator.x, "F": Oscillator.F, "F_wall": Oscillator.F_wall}
        )
    )
    if values is not None:
        sim = sim.with_values(values)
    return sim.solve(save_at=np.linspace(0, 8, 33))


def test_parameter_follows_and_freezes():
    ds = oscillator()
    t = ds.time.values
    x, F = ds.x.values, ds.F.values
    before, following, frozen = t < 2, (t > 2) & (t < 5), t > 5
    np.testing.assert_array_equal(F[before], 0)
    np.testing.assert_allclose(F[following], x[following] ** 2)
    x_kick = x[np.isclose(t, 5)][0]
    np.testing.assert_allclose(F[frozen], x_kick**2)
    F_wall = np.where(x < 0.5, 0, (x - 0.5) ** 2)
    np.testing.assert_allclose(ds.F_wall, F_wall)


def test_compiled_parameters():
    sim = Simulator(Oscillator)
    assert [str(p) for p in sim.compiled.parameters] == [
        "_F_0",
        "_F_1",
        "_mode_0",
        "_sel_F",
        "k",
        "t_kick",
        "t_on",
        "x0",
    ]


def test_with_values_on_a_lowered_parameter():
    ds = oscillator({Oscillator.F: 0.1})
    t = ds.time.values
    np.testing.assert_allclose(ds.F.values[t < 2], 0.1)
    with pytest.raises(ValueError, match="generated"):
        sim = Simulator(Oscillator)
        hidden = next(iter(sim.compiled.hidden))
        sim.with_values({hidden: 1}).solve(save_at=[0, 1])


class Derived(System):
    t = Independent(default=0)
    x: Variable = initial(default=0)
    p1: Parameter = assign(default=1)
    p2: Parameter = assign(default=2 * p1)
    eq = x.derive() << p2
    double = Event(t > 1, {p1: 2})


def test_derived_parameter_follows():
    ds = Simulator(Derived).with_solver(SOLVER).solve(save_at=[0, 1, 2])
    np.testing.assert_allclose(ds.x.sel(time=[0, 1, 2], method="nearest"), [0, 2, 6])
    with pytest.raises(ValueError, match="events change"):
        Simulator(Derived).with_values({Derived.p2: 3}).solve(save_at=[0, 2])


def test_report():
    report = model_report(Oscillator, standalone=False)
    assert "\\begin{cases}" in report
    assert "\\subsection{Events}" in report
    assert "F \\leftarrow k \\cdot x^{2}" in report
    assert "F := \\left.x^{2}\\right|_{t^*}" in report
    assert "t_{kick}" in report
    assert "\\subsection{Events}" not in model_report(StateSwitch, standalone=False)


class Compound(System):
    t = Independent(default=0)
    x: Variable = initial(default=0)
    t_off: Parameter = assign(default=1)
    eq = x.derive() << real.where(~(t < t_off) & (x > 0) | (x > 2), -x, 1)


def test_report_compound_condition():
    report = model_report(Compound, standalone=False, replace_algebraics=True)
    assert (
        "\\left(\\lnot \\left(t < t_{off}\\right) \\land x > 0\\right) \\lor x > 2"
        in report
    )


class PulseWithUnits(System):
    t = Independent(default=0 * u.s)
    x: Variable = initial(default=0 * u.m)
    a: Parameter = assign(default=2 * u.m / u.s)
    q: Parameter = assign(
        default=real.where(
            t > 2 * u.s, a, real.where(t > 1 * u.s, 3.6 * u.km / u.hour, 0 * u.m / u.s)
        )
    )
    eq = x.derive() << q


@mark.parametrize("lock", [True, False])
@mark.parametrize("backend", Backend.__args__)
def test_parameter_with_units(backend, lock):
    ds = (
        Simulator(PulseWithUnits, backend=backend, lock_conditions=lock)
        .with_solver(SOLVER)
        .with_transform({"x": PulseWithUnits.x, "q": PulseWithUnits.q})
        .solve(save_at=np.array([0, 0.5, 1.5, 2.5, 3]) * u.s)
    )
    x = ds.x.pint.to("m").pint.magnitude
    q = ds.q.pint.to("m/s").pint.magnitude
    np.testing.assert_allclose(x, [0, 0, 0.5, 2, 3], atol=1e-5)
    np.testing.assert_allclose(q, [0, 0, 1, 2, 2], atol=1e-12)


def test_select_quantity_checks_every_value():
    with pytest.raises(pint.DimensionalityError):
        select_quantity(1 * u.m, True, 1 * u.s)
    with pytest.raises(pint.DimensionalityError):
        select_quantity(1 * u.m, True, 3)
    # The units do not depend on which value is selected.
    assert select_quantity(1 * u.m, False, 0).units == u.m
    assert select_quantity(0, True, 1 * u.m).units == u.m


class ResetToThreshold(System):
    """x returns to the threshold when it crosses it, and then goes on rising."""

    x: Variable = initial(default=0)
    time_above: Variable = initial(default=0)
    x_reset: Parameter = assign(default=1)
    eq_x = x.derive() << 1
    eq_time = time_above.derive() << real.where(x > 1, 1, 0)
    reset = Event(x > 1, {x: x_reset})


@mark.parametrize("solver", solvers.__all__)
@mark.parametrize("x_reset", [1, 1 - 1e-10, 1 + 1e-10])
def test_mode_after_a_reset_to_its_threshold(solver, x_reset):
    ds = (
        Simulator(ResetToThreshold)
        .with_solver(getattr(solvers, solver)(atol=1e-8, rtol=1e-8))
        .with_values({ResetToThreshold.x_reset: x_reset})
        .solve(save_at=[0, 3], event_times=False)
    )
    np.testing.assert_allclose(ds.time_above, [0, 2], atol=1e-6)
    assert ds.attrs["events"]["reset"].size == 1


def test_sliding_mode_with_a_reset_raises():
    class Sliding(System):
        x: Variable = initial(default=0)
        eq = x.derive() << real.where(x > 1, -1, 1)
        reset = Event(x > 1, {x: 1})

    with pytest.raises(RuntimeError, match="sliding mode"):
        Simulator(Sliding).with_solver(SOLVER).solve(save_at=[0, 5])
