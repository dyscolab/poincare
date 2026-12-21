import pickle

import numpy as np
import pint
import pytest
from pytest import mark
from symbolite import real

from .. import (
    Derivative,
    Event,
    Independent,
    Parameter,
    Simulator,
    System,
    Variable,
    assign,
    initial,
    solvers,
    strip_units,
)
from ..simulator import Backend

u = pint.get_application_registry()

SOLVER = solvers.LSODA(atol=1e-9, rtol=1e-9)


class Ball(System):
    h: Variable = initial(default=1 * u.m)
    v: Variable = initial(default=0 * u.m / u.s)
    g: Parameter = assign(default=9.8 * u.m / u.s**2)
    e: Parameter = assign(default=0.9)

    eq_h = h.derive() << v
    eq_v = v.derive() << -g
    bounce = Event(h < 0 * u.m, {v: -e * v})


def bounce_times(n, h0=1.0, g=9.8, e=0.9):
    v1 = np.sqrt(2 * g * h0)
    times = [np.sqrt(2 * h0 / g)]
    for k in range(1, n):
        times.append(times[-1] + 2 * e**k * v1 / g)
    return np.array(times)


def jumps(ds, name):
    """Times where the output jumps between consecutive rows."""
    t = ds.time.pint.dequantify().time.values if hasattr(ds, "pint") else ds.time
    t = np.asarray(t, dtype=float)
    x = np.asarray(ds[name].pint.dequantify().values, dtype=float)
    dt = np.diff(t)
    return t[1:][(dt < 1e-9) & (np.abs(np.diff(x)) > 1e-6)]


@mark.parametrize("backend", Backend.__args__)
def test_bouncing_ball_backends(backend):
    ds = (
        Simulator(Ball, backend=backend)
        .with_solver(SOLVER)
        .solve(save_at=np.linspace(0, 3, 7) * u.s)
    )
    np.testing.assert_allclose(jumps(ds, "v"), bounce_times(4), rtol=1e-4)
    # The time index stays increasing, with the value before each bounce first.
    t = np.asarray(ds.time.pint.dequantify().values)
    assert np.all(np.diff(t) > 0)
    v = ds.v.pint.dequantify().values
    before, after = np.nonzero(np.isclose(t, bounce_times(1)[0], rtol=1e-6))[0]
    assert v[before] < 0 < v[after]


@mark.parametrize(
    "solver",
    [
        getattr(solvers, k)
        for k in solvers.__all__
        # Explicit low order methods need much smaller steps for this tolerance.
    ],
)
def test_bouncing_ball_solvers(solver):
    ds = (
        Simulator(Ball)
        .with_solver(solver(atol=1e-9, rtol=1e-9))
        .solve(save_at=np.linspace(0, 3, 7) * u.s)
    )
    np.testing.assert_allclose(jumps(ds, "v"), bounce_times(4), rtol=1e-3)


class Room(System):
    T: Variable = initial(default=18)
    heater: Parameter = assign(default=1)
    T_low: Parameter = assign(default=19)
    T_high: Parameter = assign(default=21)

    eq = T.derive() << -0.1 * (T - 10) + 3 * heater
    turn_on = Event(T < T_low, {heater: 1})
    turn_off = Event(T > T_high, {heater: 0})


def test_thermostat_switching_times():
    ds = (
        Simulator(Room)
        .with_solver(SOLVER)
        .with_transform({"T": Room.T, "heater": Room.heater})
        .solve(save_at=np.linspace(0, 20, 3))
    )
    # T approaches 40 when heating and 10 otherwise.
    t_off = 10 * np.log(22 / 19)
    t_on = t_off + 10 * np.log(11 / 9)
    t_off_2 = t_on + 10 * np.log(21 / 19)
    np.testing.assert_allclose(jumps(ds, "heater")[:3], [t_off, t_on, t_off_2])
    # Parameters in the output follow the changes.
    heater = ds.heater.sel(time=slice(t_off + 1e-6, t_on - 1e-6)).values
    np.testing.assert_array_equal(heater, 0)


def test_thresholds_with_values():
    ds = (
        Simulator(Room)
        .with_solver(SOLVER)
        .with_values({Room.T_high: 30})
        .solve(save_at=np.linspace(0, 40, 3))
    )
    t_off = 10 * np.log(22 / 10)
    np.testing.assert_allclose(jumps(ds, "T").size, 0)
    assert ds.T.max() == pytest.approx(30, rel=1e-6)
    assert ds.T.sel(time=t_off, method="nearest") == pytest.approx(30, rel=1e-6)


class Decay(System):
    x: Variable = initial(default=1)
    eq = x.derive() << -x
    half = Event(x < 0.5, terminal=True)


def test_terminal():
    ds = Simulator(Decay).with_solver(SOLVER).solve(t_span=(0, 10))
    assert float(ds.time[-1]) == pytest.approx(np.log(2))
    assert float(ds.x[-1]) == pytest.approx(0.5)


def test_terminal_with_save_at():
    ds = Simulator(Decay).with_solver(SOLVER).solve(save_at=np.linspace(0, 5, 51))
    assert float(ds.time[-1]) == pytest.approx(np.log(2))
    assert float(ds.x[-1]) == pytest.approx(0.5)
    np.testing.assert_allclose(ds.time[:-1], np.linspace(0, 0.6, 7))


class DecayAndReset(System):
    x: Variable = initial(default=1)
    eq = x.derive() << -x
    half = Event(x < 0.5, {x: 2}, terminal=True)


def test_terminal_with_changes():
    ds = Simulator(DecayAndReset).with_solver(SOLVER).solve(t_span=(0, 10))
    assert float(ds.time[-1]) == pytest.approx(np.log(2))
    assert float(ds.x[-1]) == 2
    assert float(ds.x[-2]) == pytest.approx(0.5)


class Crossing(System):
    x: Variable = initial(default=0)
    eq = x.derive() << 1
    up = Event(x - 1, direction=1, terminal=True)


def test_expression_trigger_with_direction():
    ds = Simulator(Crossing).with_solver(SOLVER).solve(t_span=(0, 10))
    assert float(ds.time[-1]) == pytest.approx(1)


def test_strip_units_gives_the_same_result():
    save_at = np.linspace(0, 3, 7)
    with_units = Simulator(Ball).with_solver(SOLVER).solve(save_at=save_at * u.s)
    without = Simulator(strip_units(Ball)).with_solver(SOLVER).solve(save_at=save_at)
    np.testing.assert_allclose(with_units.v.pint.dequantify().values, without.v.values)
    np.testing.assert_allclose(jumps(without, "v"), bounce_times(4), rtol=1e-4)


class TwoBalls(System):
    a = Ball(e=0.5)
    b = Ball(e=0.9, h=2 * u.m)


def test_events_in_subsystems():
    ds = (
        Simulator(TwoBalls)
        .with_solver(SOLVER)
        .solve(save_at=np.linspace(0, 2, 3) * u.s)
    )
    np.testing.assert_allclose(jumps(ds, "a.v")[:3], bounce_times(3, e=0.5), rtol=1e-4)
    np.testing.assert_allclose(
        jumps(ds, "b.v")[:1], bounce_times(1, h0=2, e=0.9), rtol=1e-4
    )


@mark.parametrize("model", [Ball, Room, TwoBalls])
def test_pickle(model):
    assert pickle.loads(pickle.dumps(model)) == model


def test_table():
    assert "bounce" in str(Ball)


@mark.parametrize("indirect", [False, True])
@mark.parametrize("added", [False, True])
def test_parameter_changed_to_an_expression_of_itself(indirect, added):
    def model(frozen):
        class Model(System):
            t = Independent(default=0)
            x: Variable = initial(default=0)
            a: Parameter = assign(default=2)
            b: Parameter = assign(default=a / 2)
            eq = x.derive() << a
            if not added:
                halve = Event(t > 1, {a: b if indirect else a / 2}, frozen=frozen)

        sim = Simulator(Model).with_transform({"a": Model.a})
        if added:
            value = Model.b if indirect else Model.a / 2
            event = Event(Model.t > 1, {Model.a: value}, frozen=frozen)
            sim = sim.with_events({"halve": event}, recompile=True)
        return sim

    with pytest.raises(ValueError, match="circular definition: .*halve.*frozen=True"):
        model(frozen=False)
    ds = model(frozen=True).solve(save_at=np.array([0, 2]))
    assert ds["a"].values[[0, -1]].tolist() == [2, 1]


def test_simultaneous_events():
    class Both(System):
        t = Independent(default=0)
        x: Variable = initial(default=0)
        a: Parameter = assign(default=0)
        b: Parameter = assign(default=0)
        eq = x.derive() << a + b
        set_a = Event(t > 1, {a: 1, b: b + 1}, frozen=True)
        set_b = Event(t > 1, {b: 2}, frozen=True)

    # set_a and set_b set b to different values at the same time.
    with pytest.raises(ValueError, match="set_a.*set_b|set_b.*set_a"):
        Simulator(Both).solve(t_span=(0, 2))

    class Compatible(System):
        t = Independent(default=0)
        x: Variable = initial(default=0)
        a: Parameter = assign(default=0)
        b: Parameter = assign(default=0)
        eq = x.derive() << a + b
        set_a = Event(t > 1, {a: b + 1}, frozen=True)
        set_b = Event(t > 1, {b: a + 2}, frozen=True)

    ds = (
        Simulator(Compatible)
        .with_solver(SOLVER)
        .with_transform({"a": Compatible.a, "b": Compatible.b, "x": Compatible.x})
        .solve(t_span=(0, 2))
    )
    # Both read the values from before the events.
    assert float(ds.a[-1]) == 1
    assert float(ds.b[-1]) == 2
    assert float(ds.x[-1]) == pytest.approx(3)


@mark.parametrize("by_time", [True, False])
@mark.parametrize("target", ["z", "v", "a", "follows", "frozen"])
def test_conflict_names_the_component(by_time, target):
    class Inner(System):
        # Other components come first in the state and in the parameters.
        x: Variable = initial(default=0)
        z: Variable = initial(default=0)
        v: Derivative = z.derive(initial=0)
        _a: Parameter = assign(default=0)
        a: Parameter = assign(default=0)
        eq_x = x.derive() << 1 + 0 * (a + _a)
        eq_z = v.derive() << 0

    class Model(System):
        t = Independent(default=0)
        m = Inner()
        trigger = (t if by_time else m.x) > 1
        first = Event(
            trigger,
            {
                "z": {m.z: 1},
                "v": {m.v: 1},
                "a": {m.a: 1},
                "follows": {m.a: m.x},
                "frozen": {m.a: m.x},
            }[target],
            frozen=target == "frozen",
        )
        second = Event(
            trigger,
            {
                "z": {m.z: 2},
                "v": {m.v: 2},
                "a": {m.a: 2},
                "follows": {m.a: 2 * m.x},
                "frozen": {m.a: 2 * m.x},
            }[target],
            frozen=target == "frozen",
        )

    name = {"z": Model.m.z, "v": Model.m.v}.get(target, Model.m.a)
    with pytest.raises(ValueError) as info:
        Simulator(Model).solve(save_at=[0, 2])
    message = str(info.value)
    assert f" and change {name} to different values. " in message
    assert message.endswith("Events: first, second.")
    # The time is a plain number.
    assert float(message.split("t=")[1].split()[0]) == pytest.approx(1)


def test_raw_events_still_work():
    sim = Simulator(Ball).with_solver(SOLVER)

    def apex(t, y, p, dy):
        return y[1]  # v, the state is sorted by name: h, v

    ds = sim.solve(save_at=np.linspace(0, 2, 3) * u.s, events=[apex])
    assert "event" in ds


@mark.parametrize("implementation", ["odeint", "numbalsoda"])
def test_solvers_without_events_raise(implementation):
    if implementation == "numbalsoda":
        pytest.importorskip("numbalsoda")
    sim = Simulator(Ball).with_solver(solvers.LSODA(implementation=implementation))
    with pytest.raises(TypeError, match="bounce"):
        sim.solve(save_at=np.linspace(0, 1, 3) * u.s)


def test_invalid_events():
    x = Variable(initial=0)
    with pytest.raises(TypeError, match="direction"):
        Event(x > 1, direction=1)
    with pytest.raises(NotImplementedError):
        Event(x > 1, terminal=2)
    with pytest.raises(TypeError, match="combined"):
        Event((x > 1) & x.eq(2))
    with pytest.raises(TypeError, match="combination of comparisons"):
        Event((x > 1) ^ (x < 2))
    with pytest.raises(pint.DimensionalityError):
        y = Variable(initial=1 * u.m)
        Event((x > 1) & (y > 1 * u.m))
    with pytest.raises(TypeError, match="Constant"):
        Event(x > 1, {assign(default=1, constant=True): 2})
    with pytest.raises(pint.DimensionalityError):
        Event(Variable(initial=1 * u.m) > 1 * u.s)
    with pytest.raises(pint.DimensionalityError):
        Event(x > 1, {Variable(initial=1 * u.m): 1 * u.s})

    class HighestDerivative(System):
        x: Variable = initial(default=0)
        eq = x.derive() << 1
        reset = Event(x > 1, {x.derive(): 0})

    with pytest.raises(TypeError, match="equation"):
        Simulator(HighestDerivative)


def test_second_order_state_can_be_reset():
    class Spring(System):
        x: Variable = initial(default=1)
        v = x.derive(initial=0)
        eq = v.derive() << -x
        stop = Event(x < 0, {v: 0, x: 0})

    ds = Simulator(Spring).with_solver(SOLVER).solve(save_at=np.linspace(0, 3, 4))
    np.testing.assert_allclose(ds.x.sel(time=3), 0, atol=1e-9)
    assert jumps(ds, "v")[0] == pytest.approx(np.pi / 2)


class Window(System):
    t = Independent(default=0)
    x: Variable = initial(default=0)
    n: Variable = initial(default=0)
    eq_x = x.derive() << 1
    eq_n = n.derive() << 0
    # Becomes true at t = 1.5, false again at t = 2.
    inside = Event((x > 1) & ~(x >= 2) & (t > 1.5), {n: n + 1})
    # x < 0.5 is true at the start, which is not a crossing: fires at x = 3.
    outside = Event((x < 0.5) | (x > 3), {n: n + 10})


def test_trigger_errors_show_names():
    class Named(System):
        y: Variable = initial(default=0)
        p: Parameter = assign(default=1)

    # Names, not default values (0 == 1).
    with pytest.raises(TypeError, match="got y == p$"):
        Event((Named.y > 1) & Named.y.eq(Named.p))


def test_combined_trigger():
    assert Window.inside.direction == 1
    # A narrow window can fall inside one solver step: limit the step.
    solver = solvers.LSODA(atol=1e-9, rtol=1e-9, max_step=0.1)
    ds = Simulator(Window).with_solver(solver).solve(save_at=np.linspace(0, 4, 9))
    np.testing.assert_allclose(jumps(ds, "n"), [1.5, 3])
    assert ds.n.values[-1] == 11


@mark.parametrize("comparison", ["gt", "ge", "lt", "le"])
def test_mode_at_threshold(comparison):
    # x stays exactly at the threshold: the condition does not cross, so its mode
    # does not switch at every step.
    class AtThreshold(System):
        x: Variable = initial(default=0)
        y: Variable = initial(default=0)
        eq_x = x.derive() << -x
        eq_y = y.derive() << real.piecewise((1, getattr(real, comparison)(x, 0)), 2)

    ds = Simulator(AtThreshold).solve(save_at=np.linspace(0, 1, 3))
    rate = 1 if comparison in ("ge", "le") else 2
    np.testing.assert_allclose(ds.y, rate * np.linspace(0, 1, 3))


def test_event_times_in_attrs():
    ds = Simulator(Ball).with_solver(SOLVER).solve(save_at=np.linspace(0, 3, 4) * u.s)
    times = ds.attrs["events"]["bounce"]
    assert times.units == u.s
    np.testing.assert_allclose(times.magnitude, bounce_times(len(times)), rtol=1e-6)
    # The times follow the units of save_at.
    ds = Simulator(Ball).with_solver(SOLVER).solve(save_at=np.linspace(0, 3, 4) * u.ms)
    assert ds.attrs["events"]["bounce"].units == u.ms
    assert ds.attrs["events"]["bounce"].size == 0  # never fired within 3 ms


def test_event_times_terminal_and_without_units():
    ds = Simulator(Decay).with_solver(SOLVER).solve(save_at=np.linspace(0, 2, 5))
    times = ds.attrs["events"]["half"]
    assert isinstance(times, np.ndarray)
    np.testing.assert_allclose(times, [np.log(2)], rtol=1e-6)


def test_no_event_attrs_for_locked_conditions():
    class Pulse(System):
        t = Independent(default=0)
        x: Variable = initial(default=0)
        eq = x.derive() << real.piecewise((1, t < 1), 0)

    ds = Simulator(Pulse).solve(save_at=np.linspace(0, 2, 3))
    assert "events" not in ds.attrs


def test_event_times_option():
    save_at = np.linspace(0, 3, 4) * u.s
    sim = Simulator(Ball).with_solver(SOLVER)
    with_rows = sim.solve(save_at=save_at)
    without = sim.solve(save_at=save_at, event_times=False)
    n_bounces = with_rows.attrs["events"]["bounce"].size
    assert with_rows.sizes["time"] == save_at.size + 2 * n_bounces
    np.testing.assert_allclose(without.time.pint.magnitude, save_at.magnitude)
    np.testing.assert_allclose(
        without.h.pint.magnitude,
        with_rows.h.sel(time=save_at).pint.magnitude,
    )
    # The times are still listed.
    np.testing.assert_array_equal(
        without.attrs["events"]["bounce"], with_rows.attrs["events"]["bounce"]
    )


def test_event_times_option_terminal():
    ds = (
        Simulator(Decay)
        .with_solver(SOLVER)
        .solve(save_at=np.linspace(0, 2, 5), event_times=False)
    )
    np.testing.assert_allclose(ds.time, [0, 0.5])
    np.testing.assert_allclose(ds.attrs["events"]["half"], [np.log(2)], rtol=1e-6)


def test_used_parameters():
    class Switching(System):
        x: Variable = initial(default=1)
        k: Parameter = assign(default=1)
        j: Parameter = assign(default=2)
        eq = x.derive() << -k * x * real.piecewise((j, x > 0.5), 1)
        ev = Event(x < 0.3, {k: 2 * x})

    sim = Simulator(Switching)
    assert set(sim.compiled.hidden) <= set(sim.compiled.parameters)
    assert len(sim.compiled.hidden) > 0
    assert set(sim.used_parameters) == {Switching.k, Switching.j}
    assert sim.used_variables == [Switching.x]
    p = sim.with_values({Switching.k: 3}).create_problem().p
    assert p[sim.parameter_index(Switching.k)] == 3
    assert p[sim.parameter_index(Switching.j)] == 2


class Phase(System):
    """The phase p returns to 0 each time it reaches 1."""

    r: Parameter = assign(default=1)
    p: Variable = initial(default=0)
    x: Variable = initial(default=1)
    eq_p = p.derive() << r
    eq_x = x.derive() << -x
    wrap = Event(p > 1, {p: p - 1})


@mark.parametrize("event_times", [True, False])
@mark.parametrize("solver", solvers.__all__)
def test_event_at_the_final_time(solver, event_times):
    # The last event is within rounding of T, on either side of it.
    sim = Simulator(Phase).with_solver(getattr(solvers, solver)(rtol=1e-8, atol=1e-9))
    for T in (1, 3, 60):
        for n in (*range(1, 11), 35, 47, 60):
            ds = sim.with_values({Phase.r: n / T}).solve(
                save_at=[0, T], event_times=event_times
            )
            assert ds.attrs["events"]["wrap"].size in (n - 1, n)
            last = ds.sel(time=T)
            np.testing.assert_allclose(last.x, np.exp(-T), atol=1e-5)
            # The value before or after the event.
            assert min(abs(last.p), abs(last.p - 1)) < 1e-6
            if not event_times:
                np.testing.assert_array_equal(ds.time, [0, T])


class PhaseOnly(System):
    r: Parameter = assign(default=1)
    p: Variable = initial(default=0)
    eq_p = p.derive() << r
    wrap = Event(p > 1, {p: p - 1})


@mark.parametrize("solver", solvers.__all__)
def test_save_at_the_time_of_an_event(solver):
    save_at = np.linspace(0, 60, 7)
    sim = (
        Simulator(PhaseOnly)
        .with_solver(getattr(solvers, solver)(rtol=1e-8, atol=1e-9))
        .with_values({PhaseOnly.r: 2 / 60})
    )
    ds = sim.solve(save_at=save_at, event_times=False)
    np.testing.assert_array_equal(ds.time, save_at)
    np.testing.assert_allclose(ds.p[[1, 2, 4, 5]], [1 / 3, 2 / 3, 1 / 3, 2 / 3])
    assert min(abs(ds.p[3]), abs(ds.p[3] - 1)) < 1e-6
    # The rows of the events are only added to these.
    with_rows = sim.solve(save_at=save_at)
    np.testing.assert_array_equal(with_rows.p.sel(time=save_at), ds.p)


class SameThreshold(System):
    """x = sin(t) crosses 0.5 up at pi / 6 and down at 5 pi / 6."""

    t = Independent(default=0)
    x: Variable = initial(default=0)
    n: Variable = initial(default=0)
    a: Variable = initial(default=0)
    x0: Parameter = assign(default=0.5)
    eq_x = x.derive() << real.cos(t)
    eq_n = n.derive() << 0
    eq_a = a.derive() << (
        real.where(x > x0, 1, 0)
        + real.where(x <= x0, 10, 0)
        + real.where(~(x > x0), 100, 0)
        + real.where(x0 > x, 1000, 0)
    )
    up = Event(x > x0, {n: n + 1})
    down = Event(x < x0, {n: n + 10})
    down_swapped = Event(x0 > x, {a: a})
    both = Event(x - x0)
    only_recorded = Event(x > x0)


@mark.parametrize("backend", Backend.__args__)
def test_events_with_the_same_threshold(backend):
    sim = Simulator(SameThreshold, backend=backend).with_solver(SOLVER)
    # x > x0 and x <= x0 share a mode, and x0 > x has its own, with the same g.
    assert len([p for p in sim.compiled.parameters if "_mode" in str(p)]) == 2
    assert len({id(e.g) for e in sim.compiled.events}) == 1

    ds = sim.solve(save_at=[0, 2, 5])
    up, down = np.pi / 6, 5 * np.pi / 6
    times = ds.attrs["events"]
    np.testing.assert_allclose(times["up"], [up], rtol=1e-6)
    np.testing.assert_allclose(times["only_recorded"], [up], rtol=1e-6)
    np.testing.assert_allclose(times["down"], [down], rtol=1e-6)
    np.testing.assert_allclose(times["down_swapped"], [down], rtol=1e-6)
    np.testing.assert_allclose(times["both"], [up, down], rtol=1e-6)
    np.testing.assert_allclose(ds.n.sel(time=[0, 2, 5]), [0, 1, 11])
    above = np.array([0, 2 - up, down - up])
    below = np.array([0, 2, 5]) - above
    np.testing.assert_allclose(
        ds.a.sel(time=[0, 2, 5]), above + 1110 * below, rtol=1e-5
    )


def test_events_with_different_thresholds_are_not_merged():
    class Two(System):
        x: Variable = initial(default=0)
        y: Variable = initial(default=0)
        eq_x = x.derive() << 1
        eq_y = y.derive() << real.where(x > 1, 1, 0)
        a = Event(x > 2)
        b = Event(y > 1)
        c = Event(x + 1)  # -1, not 1

    assert len({id(e.g) for e in Simulator(Two).compiled.events}) == 4


@mark.parametrize("rate", [1, -1])
def test_modes_at_the_same_threshold(rate):
    # x rests exactly at the threshold until t = 1, where both comparisons are
    # false. Leaving it to each side makes a different one true.
    class Leaves(System):
        t = Independent(default=0)
        x: Variable = initial(default=1)
        y: Variable = initial(default=0)
        eq_x = x.derive() << real.where(t > 1, rate, 0)
        eq_y = y.derive() << real.piecewise((1, x > 1), (10, x < 1), 100)

    sim = Simulator(Leaves).with_solver(SOLVER)
    ds = sim.solve(save_at=[0, 1, 3])
    y = 100 + 2 * (1 if rate > 0 else 10)
    np.testing.assert_allclose(ds.y.sel(time=3), y, rtol=1e-5)
