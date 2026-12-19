import numpy as np
import pint
import pytest
from pytest import mark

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
)
from ..simulator import Backend

u = pint.get_application_registry()


class Model(System):
    t: Independent = Independent()
    c: Constant = assign(default=1, constant=True)
    d: Constant = assign(default=2, constant=True)
    k: Parameter = assign(default=2 * c)
    x: Variable = initial(default=c)
    y: Variable = initial(default=0)
    eq_x = x.derive() << c
    eq_y = y.derive() << k


@mark.parametrize("backend", Backend.__args__)
def test_with_values_changes_constants(backend):
    """In equations, initial values, parameters and outputs."""
    sim = Simulator(Model, backend=backend).with_transform(
        {"x": Model.x, "y": Model.y, "c": Model.c}
    )
    for c, s in [(1, sim), (5, sim.with_values({Model.c: 5}))]:
        ds = s.solve(save_at=[0, 1])
        np.testing.assert_allclose(ds["x"], [c, 2 * c], rtol=1e-6)
        np.testing.assert_allclose(ds["y"], [0, 2 * c], rtol=1e-6)
        np.testing.assert_allclose(ds["c"], [c, c])


def test_constants_in_events():
    # d is only used by the event.
    sim = Simulator(Model).with_events(
        {"e": Event(Model.t > 1, {Model.y: Model.c + Model.d})}
    )
    ds = sim.with_values({Model.c: 5, Model.d: 7}).solve(save_at=[0, 2])
    np.testing.assert_allclose(ds["y"][-1], 12 + 10, rtol=1e-6)


def test_constants_without_default_and_with_units():
    class Units(System):
        c: Constant = assign(default=1 * u.m / u.s, constant=True)
        x: Variable = initial(default=0 * u.m)
        eq = x.derive() << c

    times = [0, 1] * u.s
    ds = Simulator(Units).with_values({Units.c: 300 * u.cm / u.s}).solve(save_at=times)
    np.testing.assert_allclose(ds["x"].pint.to("m").pint.magnitude, [0, 3], rtol=1e-6)
    with pytest.raises(pint.DimensionalityError):
        Simulator(Units).with_values({Units.c: 3 * u.m}).solve(save_at=times)

    class Missing(System):
        a: Constant = assign(default=None, constant=True)
        b: Constant = assign(default=a, constant=True)
        x: Variable = initial(default=0)
        eq = x.derive() << b

    with pytest.raises(TypeError, match="Missing initial value for a"):
        Simulator(Missing).solve(save_at=[0, 1])
    ds = Simulator(Missing).with_values({Missing.a: 3}).solve(save_at=[0, 1])
    np.testing.assert_allclose(ds["x"], [0, 3], rtol=1e-6)
