import numpy as np
from pytest import mark

from ... import Constant, Parameter, System, Variable
from ...simulator import Simulator
from ...types import Independent, assign, initial


class Model(System):
    time = Independent(default=0)
    c = Constant(default=0)
    unused = Constant(default=0)
    x = Variable(initial=c)
    y = Variable(initial=0)
    k = Parameter(default=1)
    F = Parameter(default=time)

    eq_x = x.derive() << k * x
    eq_y = y.derive() << F


times = np.linspace(0, 10, 100)


def test_one_variable():
    ds_all = Simulator(Model).solve(save_at=times)
    ds = Simulator(Model).with_transform({"x": Model.x}).solve(save_at=times)

    assert ds.sizes["time"] == ds_all.sizes["time"]
    assert (ds["x"].values == ds_all["x"].values).all()
    assert set(ds.data_vars) == {"x"}


def test_sum_variable():
    ds_all = Simulator(Model).solve(save_at=times)
    ds = (
        Simulator(Model).with_transform({"sum": Model.x + Model.y}).solve(save_at=times)
    )

    assert ds.sizes["time"] == ds_all.sizes["time"]
    assert (ds["sum"].values == (ds_all["x"].values + ds_all["y"].values)).all()
    assert set(ds.data_vars) == {"sum"}


@mark.xfail(reason="not implemented")
def test_non_variable():
    # Should it shortcut and skip the solver?
    sim = Simulator(Model, transform={"c": Model.c})

    ds = sim.solve(save_at=times)
    assert np.all(ds["c"].values == Model.c.default)

    ds = sim.solve(save_at=times, values={Model.c: Model.c.default + 1})
    assert np.all(ds["c"].values == Model.c.default + 1)


def test_number():
    sim = Simulator(Model).with_transform({"my_number": 1})
    ds = sim.solve(save_at=times)
    assert np.all(ds["my_number"].values == 1)


@mark.xfail(reason="not implemented")
def test_unused_variable():
    sim = Simulator(Model, transform={"unused": Model.unused})

    ds = sim.solve(save_at=times)
    assert np.all(ds["unused"].values == Model.unused.default)

    ds = sim.solve(
        save_at=times,
        values={Model.unused: Model.unused.default + 1},
    )
    assert np.all(ds["unused"].values == Model.unused.default + 1)


@mark.xfail(reason="Optimization not implemented.")
def test_unused_variable_skips_solver():
    """If the transform does not need to integrate the equations, it could skip that."""
    sim = Simulator(Model, transform={"unused": Model.unused})
    ds = sim.solve(save_at=times, solver=None)
    assert np.all(ds["unused"].values == Model.unused.default)


def test_change_parameters_not_used_by_equations():
    class Model(System):
        x: Variable = initial(default=1)
        k: Parameter = assign(default=1)
        a: Parameter = assign(default=2)
        b: Parameter = assign(default=10 * a)
        c: Constant = assign(default=3, constant=True)
        eq = x.derive() << -k * x

    outputs = {"k": Model.k, "a": Model.a, "b": Model.b, "c": Model.c}
    sim = Simulator(Model).with_transform(outputs)

    def values(changes):
        ds = sim.with_values(changes).solve(save_at=np.array([0, 1]))
        return {k: ds[k].values[-1] for k in outputs}

    assert values({}) == {"k": 1, "a": 2, "b": 20, "c": 3}
    assert values({Model.a: 5}) == {"k": 1, "a": 5, "b": 50, "c": 3}
    assert values({Model.b: 7, Model.c: 4}) == {"k": 1, "a": 2, "b": 7, "c": 4}
