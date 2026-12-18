from types import new_class

import numpy as np
import pint
import pytest
from pytest import mark
from symbolite import Real, real
from symbolite.core.function import UserFunction

from .. import (
    Constant,
    Event,
    Independent,
    Parameter,
    Simulator,
    System,
    Variable,
    assign,
    initial,
    simulator,
    solvers,
)
from ..simulator import Backend

u = pint.get_application_registry()

SOLVER = solvers.LSODA(atol=1e-9, rtol=1e-9)
TIMES = np.linspace(0, 4, 21)


class Base(System, abstract=True):
    t: Independent = Independent()
    x: Variable = initial(default=1)
    unused: Variable = initial(default=3)
    c: Constant = assign(default=0.1, constant=True)
    k: Parameter = assign(default=0.5)
    a: Parameter = assign(default=1)
    k2: Parameter = assign(default=2 * k)
    k3: Parameter = assign(default=k2 * a)
    pulse: Parameter = assign(default=real.where(t < 3, 0.2, 0))
    unused_k: Parameter = assign(default=k3 + 1)
    # A locked condition on a parameter that depends on others.
    eq = x.derive() << -k3 * x + pulse + c + real.where(x < k3, -0.1, 0)


class Model(Base):
    pass


M = Model

# name: (events, whether the compiled equations are reused, without recompile=True)
CASES = {
    "reset": ({"dose": Event(M.t > 1, {M.x: M.x + 1})}, True),
    "state trigger": ({"dose": Event(M.x < 0.5, {M.x: M.x + 1})}, True),
    "terminal": ({"stop": Event(M.x < 0.5, terminal=True)}, True),
    "only recorded": ({"half": Event(M.x < 0.5)}, True),
    "direct parameter": ({"off": Event(M.t > 1, {M.k3: 0.1})}, True),
    "dependent parameters": ({"off": Event(M.t > 1, {M.k: 0.1})}, True),
    "frozen": ({"off": Event(M.x < 0.5, {M.k: M.x * M.k2}, frozen=True)}, True),
    "both parameters, one event": ({"e": Event(M.t > 1, {M.k: 0.1, M.a: 3})}, True),
    "trigger on a dependent parameter": (
        {"off": Event(M.t > 1, {M.k: 0.1}), "low": Event(M.x < M.k3, {M.x: 2})},
        True,
    ),
    "parameters changed by simultaneous events": (
        {"one": Event(M.t > 1, {M.k: 0.1}), "two": Event(M.t > 1, {M.a: 3})},
        True,
    ),
    "parameters changed by different events": (
        {"one": Event(M.t > 1, {M.k: 0.1}), "two": Event(M.x < 0.5, {M.a: 3})},
        True,
    ),
    "constant that depends on parameters": (
        {"e": Event(M.t > 1, {M.k: M.a * M.c, M.x: M.unused_k + M.pulse})},
        True,
    ),
    "derivative in the trigger": ({"e": Event(M.x.derive() > -0.2, {M.x: 2})}, True),
    "condition on a dependent parameter": (
        {"e": Event(M.t > 1, {M.k: 1.5}), "f": Event(M.t > 2, {M.k: 0.2})},
        True,
    ),
    "value depends on another change": (
        {"one": Event(M.t > 1, {M.k: M.a}), "two": Event(M.t > 2, {M.a: 3})},
        False,
    ),
    "two follow the same parameter": (
        {"on": Event(M.t > 1, {M.k: M.x}), "off": Event(M.t > 2, {M.k: 0.1})},
        False,
    ),
    "follows": ({"on": Event(M.t > 1, {M.k: M.x})}, False),
    "time-dependent parameter": ({"on": Event(M.t > 1, {M.pulse: 1})}, False),
    "unused variable": ({"on": Event(M.t > 1, {M.unused: M.x})}, False),
}


def declare(events):
    """The same model with the events in the class."""

    def body(namespace):
        for name, e in events.items():
            namespace[name] = Event(
                e.trigger, e.changes, terminal=e.terminal, frozen=e.frozen
            )

    return new_class("Declared", (Base,), {}, body)


def assert_same(actual, expected, **kwargs):
    assert set(actual.data_vars) == set(expected.data_vars)
    assert actual.time.size == expected.time.size
    np.testing.assert_allclose(actual.time, expected.time, rtol=1e-6)
    for k in expected.data_vars:
        np.testing.assert_allclose(actual[k], expected[k], rtol=1e-6)
    assert actual.attrs["events"].keys() == expected.attrs["events"].keys()
    for k, v in expected.attrs["events"].items():
        np.testing.assert_allclose(actual.attrs["events"][k], v, rtol=1e-6)


@mark.parametrize("backend", Backend.__args__)
@mark.parametrize("case", CASES)
def test_same_as_declared(case, backend):
    events, reused = CASES[case]
    base = Simulator(Model, backend=backend).with_solver(SOLVER)
    declared = Simulator(declare(events), backend=backend).with_solver(SOLVER)
    if not reused:
        with pytest.raises(ValueError, match="recompile=True"):
            base.with_events(events)
    added = base.with_events(events, recompile=True)
    assert (added.compiled.func is base.compiled.func) == reused

    outputs = {"x": M.x, "k": M.k, "k3": M.k3, "rate": M.k2 * M.x}
    for values in ({}, {M.x: 2, M.a: 1.5}):
        for sims in (
            (added, declared),
            (added.with_transform(outputs), declared.with_transform(outputs)),
            # The order of with_transform, with_values and with_events is irrelevant.
            (
                base.with_transform(outputs).with_events(events, recompile=True),
                declared.with_transform(outputs),
            ),
        ):
            assert_same(*(sim.with_values(values).solve(save_at=TIMES) for sim in sims))


def test_does_not_change_the_simulator():
    base = Simulator(Model).with_values({M.x: 2})
    before = base.solve(save_at=TIMES)
    event = Event(M.t > 1, {M.x: 0})
    added = base.with_events({"off": event})
    added.solve(save_at=TIMES)

    assert base.solve(save_at=TIMES).identical(before)
    assert "events" not in before.attrs
    assert event.name == ""
    assert added.values == base.values


def test_append():
    base = Simulator(Model)
    one = base.with_events({"one": Event(M.t > 1, {M.x: 5})})
    two = one.with_events({"two": Event(M.t > 2, {M.x: 7})})

    def names(sim):
        return set(sim.solve(save_at=TIMES).attrs.get("events", {}))

    assert names(one) == {"one"}
    assert names(two) == {"one", "two"}
    assert two.compiled.func is base.compiled.func
    assert names(two.with_events({"new": Event(M.t > 3)}, append=False)) == {"new"}
    assert names(two.with_events({}, append=False)) == set()

    replaced = two.with_events({"one": Event(M.t > 3)})
    times = replaced.solve(save_at=TIMES).attrs["events"]
    np.testing.assert_allclose(times["one"], [3])


def test_recompile():
    base = Simulator(Model)
    on = {"on": Event(M.t > 1, {M.k: M.x})}
    dose = {"dose": Event(M.t > 2, {M.x: 1})}
    with pytest.raises(ValueError, match=r"- on: k would follow x"):
        base.with_events(on | dose)

    both = base.with_events(on | dose, recompile=True)
    assert both.compiled.func is not base.compiled.func
    # The new equations are reused too, also when a simple event is replaced.
    moved = {"dose": Event(M.t > 3, {M.x: 2})}
    again = both.with_events(moved)
    assert again.compiled.func is both.compiled.func
    expected = Simulator(declare(on | moved)).solve(save_at=TIMES)
    assert_same(again.solve(save_at=TIMES), expected)

    with pytest.raises(ValueError, match="k follows an expression"):
        both.with_events({"off": Event(M.t > 2, {M.k: 0})})

    # Without the events that changed the equations, those of the system are reused.
    back = both.with_events(dose, append=False)
    assert back.compiled.func is base.compiled.func

    # recompile=True does not compile the equations if it is not needed.
    sim = base.with_events(dose, recompile=True)
    assert sim.compiled.func is base.compiled.func


def test_with_declared_events():
    """The added events change what the declared ones depend on."""

    declared = {"low": Event(M.x < 0.5, {M.k: 2 * M.c, M.a: M.k2})}
    frozen = {"low": Event(M.x < 0.5, {M.k: 2 * M.c, M.a: M.k2}, frozen=True)}
    for events, added, reused in [
        (frozen, {"e": Event(M.t > 2, {M.k: 1})}, True),
        (frozen, {"e": Event(M.x < 0.5, {M.x: M.k3})}, True),
        # a already follows k2 in the equations, since the same event changes k.
        (declared, {"e": Event(M.t > 2, {M.k: 1})}, True),
        ({"f": Event(M.t > 1, {M.a: M.k})}, {"e": Event(M.t > 2, {M.k: 1})}, False),
    ]:
        base = Simulator(declare(events)).with_solver(SOLVER)
        if not reused:
            with pytest.raises(ValueError, match="recompile=True"):
                base.with_events(added)
        sim = base.with_events(added, recompile=True)
        assert (sim.compiled.func is base.compiled.func) == reused
        expected = Simulator(declare(events | added)).with_solver(SOLVER)
        assert_same(sim.solve(save_at=TIMES), expected.solve(save_at=TIMES))


def test_fixed_times():
    class Switch(System):
        t: Independent = Independent()
        x: Variable = initial(default=0)
        t_on: Parameter = assign(default=1)
        k: Parameter = assign(default=1)
        k2: Parameter = assign(default=2 * k)
        eq = x.derive() << real.where(t > t_on, k2, 0)

    sim = Simulator(Switch)
    fixed = sim.with_events({"off": Event(Switch.t > 2, {Switch.k: 0})})
    assert fixed.compiled.event_roots is not None
    ds = fixed.solve(save_at=TIMES)
    np.testing.assert_allclose(ds["x"][-1], 2, rtol=1e-6)
    state = sim.with_events({"off": Event(Switch.x > 1, {Switch.k: 0})})
    assert state.compiled.event_roots is None
    np.testing.assert_allclose(state.solve(save_at=TIMES)["x"][-1], 1, rtol=1e-4)
    # The time of the locked condition is no longer known before integrating.
    moved = sim.with_events({"e": Event(Switch.t > 0.5, {Switch.t_on: 3})})
    assert moved.compiled.event_roots is None
    np.testing.assert_allclose(moved.solve(save_at=TIMES)["x"][-1], 2, rtol=1e-4)


def test_names_of_a_sequence():
    class Declared(System):
        t: Independent = Independent()
        x: Variable = initial(default=1)
        eq = x.derive() << -x
        event_1 = Event(t > 1, {x: 1})

    D = Declared
    sim = Simulator(D).with_events([Event(D.t > 2), Event(D.t > 3)])
    sim = sim.with_events([Event(D.t > 3.5)])
    times = sim.solve(save_at=TIMES).attrs["events"]
    assert {k: round(float(t[0]), 6) for k, t in times.items()} == {
        "event_0": 2,
        "event_1": 1,
        "event_2": 3,
        "event_3": 3.5,
    }
    with pytest.raises(ValueError, match="event_1 is already an event of the system"):
        sim.with_events({"event_1": Event(D.t > 2)})


def test_values_of_changed_parameters():
    sim = Simulator(Model).with_events({"off": Event(M.t > 1, {M.k: 0.1})})
    assert M.k in sim.used_parameters
    # Like with a declared event, k3 is calculated from k, so it cannot be set.
    assert M.k3 not in sim.used_parameters
    with pytest.raises(ValueError, match="k3 depends on components that events"):
        sim.with_values({M.k3: 1}).solve(save_at=TIMES)


def test_invalid_events():
    class Other(System):
        z: Variable = initial(default=1)
        eq = z.derive() << -z

    sim = Simulator(Model)
    with pytest.raises(ValueError, match="z, used by one, is not in the system"):
        sim.with_events({"one": Event(Other.z > 1, {M.x: 1})})
    with pytest.raises(ValueError, match="z, used by one, is not in the system"):
        sim.with_events({"one": Event(M.x > 1, {Other.z: 1})})
    with pytest.raises(TypeError, match="must be a poincare.Event"):
        sim.with_events({"one": M.x > 1})
    with pytest.raises(TypeError, match="mapping from names to Events"):
        sim.with_events(Event(M.x > 1))


def test_subsystem_and_units():
    class Decay(System):
        x: Variable = initial(default=1 * u.m)
        k: Parameter = assign(default=1 / u.s)
        eq = x.derive() << -k * x

    class Big(System):
        one = Decay()
        two = Decay(x=2 * u.m)

    # No Independent in the system: the event brings its own.
    t = Independent(default=0 * u.s)
    times = np.linspace(0, 2, 5) * u.s
    for model in (Big, Big()):
        sim = Simulator(model).with_solver(SOLVER)
        ds = sim.with_events(
            {"off": Event(t > 1000 * u.ms, {model.two.k: 0 / u.s})}
        ).solve(save_at=times)
        one = ds["one.x"].pint.to("m").pint.magnitude[-1]
        two = ds["two.x"].pint.to("m").pint.magnitude[-1]
        np.testing.assert_allclose([one, two], [np.exp(-2), 2 * np.exp(-1)], rtol=1e-6)
        np.testing.assert_allclose(ds.attrs["events"]["off"].to("s").magnitude, [1])

    with pytest.raises(ValueError, match="is not in the system"):
        sim.with_events([Event(Independent() > 1)])


def test_second_order():
    class Oscillator(System):
        x: Variable = initial(default=1)
        v = x.derive(initial=0)
        eq = v.derive() << -x

    osc = Oscillator
    base = Simulator(osc).with_solver(SOLVER)
    sim = base.with_events({"stop": Event(osc.x < 0, {osc.v: 0})})
    assert sim.compiled.func is base.compiled.func
    ds = sim.solve(save_at=np.linspace(0, 3, 4))
    np.testing.assert_allclose(ds["x"][-1], 0, atol=1e-6)
    with pytest.raises(TypeError, match="given by its equation"):
        base.with_events({"bad": Event(osc.x < 0, {osc.v.derive(): 0})})


@mark.parametrize("backend", Backend.__args__)
def test_user_functions(backend):
    """User functions in events and in parameters that depend on changed ones."""
    double = UserFunction("double", output_type=Real)
    double.register_impl(lambda x: 2 * x, "default")

    class Double(System):
        t: Independent = Independent()
        x: Variable = initial(default=1)
        k: Parameter = assign(default=1)
        k2: Parameter = assign(default=double(k))
        eq = x.derive() << -k2 * x

    sim = Simulator(Double, backend=backend).with_solver(SOLVER)
    ds = sim.with_events(
        {"e": Event(Double.t > 1, {Double.x: double(Double.x), Double.k: 0.5})}
    ).solve(save_at=[0, 2])
    np.testing.assert_allclose(ds["x"][-1], 2 * np.exp(-3), rtol=1e-6)
