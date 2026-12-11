import numpy as np
import pint
import xarray as xr
from pint import PintError
from pytest import raises
from symbolite import real

from ...simulator import Simulator
from ...types import Constant, Parameter, System, Variable, assign, initial
from ..reactions import MassAction, RateLaw
from ..rebop.rebop import RebopSimulator

u = pint.get_application_registry()


def compare_rebop_and_ode(model: type[System], values=None):
    if values is None:
        values = {}
    sim = Simulator(model)
    sol = sim.with_values(values).solve(save_at=np.arange(0, 51, 1))
    rsim = RebopSimulator(model)
    r_sol = rsim.with_values(values).solve(n_points=50, upto_t=50, rng=1)
    tolerance = 0.1
    assert np.abs(((sol - r_sol) / (sol + r_sol) * 2 <= tolerance).to_array()).all()


def test_rebop():
    class Model(System):
        A: Variable = initial(default=1e4)
        B: Variable = initial(default=1e4)
        AB: Variable = initial(default=100)
        reaction_rate: Parameter = assign(default=1e-9)

        eq1 = MassAction(
            reactants=[A, 2 * B],
            products=[AB],
            rate=reaction_rate,
        )
        eq2 = MassAction(reactants=[], products=[B], rate=1e-9)
        eq3 = MassAction(reactants=[B], products=[], rate=1e-9)

    compare_rebop_and_ode(Model)


def test_arbitrary_rate_in_rebop():
    class Model(System):
        A: Variable = initial(default=1e4)
        B: Variable = initial(default=1e4)
        AB: Variable = initial(default=100)
        reaction_rate: Parameter = assign(
            default=(A**2 + B) / (B + 1) + real.sqrt(B) ** 2
        )

        eq1 = MassAction(
            reactants=[A, 2 * B],
            products=[AB],
            rate=1e-14 * reaction_rate,
        )
        eq2 = RateLaw(reactants=[], products=[B], rate_law=1e-14 * reaction_rate)

    compare_rebop_and_ode(Model)


def test_no_non_reaction_equations():
    class Model(System):
        A: Variable = initial(default=1e4)
        B: Variable = initial(default=1e4)
        eq1 = MassAction(
            reactants=[A],
            products=[B],
            rate=1,
        )
        eq2 = A.derive() << 1

    try:
        RebopSimulator(Model)
    except TypeError:
        return
    else:
        assert False


def test_changed_initials():
    class Model(System):
        c: Constant = assign(default=1, constant=True)
        A_0: Constant = assign(default=1e4, constant=True)
        A: Variable = initial(default=A_0)
        B: Variable = initial(default=1000)
        p: Parameter = assign(default=A**2 * c)

        r1 = MassAction(reactants=[A], products=[B], rate=1e-6 * c)
        r2 = RateLaw(reactants=[A], products=[B], rate_law=1e-6 * c * p)

    compare_rebop_and_ode(Model)
    compare_rebop_and_ode(Model, values={Model.A_0: 2e4, Model.B: 2000, Model.c: 2})


def test_rebop_units():
    class Model(System):
        A: Variable = initial(default=1e4)
        B: Variable = initial(default=1e4)
        AB: Variable = initial(default=100)
        reaction_rate: Parameter = assign(default=1e-9 / u.s)

        eq1 = MassAction(
            reactants=[A, 2 * B],
            products=[AB],
            rate=reaction_rate,
        )

    rsim = RebopSimulator(Model)
    ds_s = rsim.solve(upto_t=1 * u.s, n_points=2)
    assert ds_s.time.pint.units == u.s

    ds_ms = rsim.solve(upto_t=1000 * u.ms, n_points=2)
    assert ds_ms.time.pint.units == u.ms

    with raises(PintError):
        rsim.solve(upto_t=1, n_points=2)

    with raises(TypeError):
        rsim.solve(upto_t=1 * u.s, n_points=2, values={Model.A: 1 * u.m})


def test_rebop_initial_value_units():
    """Copy numbers must be dimensionless: an amount of substance would be
    converted to moles and silently truncated to 0 copies."""

    def make_model(value):
        class Model(System):
            A: Variable = initial(default=value)
            k: Parameter = assign(default=1 / u.s)
            decay = MassAction(reactants=[A], products=[], rate=k)

        return Model

    for value in (20, 20 * u.count):
        ds = RebopSimulator(make_model(value)).solve(upto_t=1 * u.s, n_points=2, rng=0)
        assert ds["A"].values[0] == 20

    for value in (1000 * u.molecule, 1 * u.mol):
        with raises(pint.DimensionalityError):
            RebopSimulator(make_model(value)).solve(upto_t=1 * u.s, n_points=2)

    model = make_model(20)
    with raises(pint.DimensionalityError):
        RebopSimulator(model).with_values({model.A: 1000 * u.molecule}).solve(
            upto_t=1 * u.s, n_points=2
        )


def test_mass_action_rate_expression_respects_stoichiometry():
    # A rate that is an expression of parameters must still follow mass action,
    # so 2 A -> B cannot fire with a single A molecule left.
    class Model(System):
        A: Variable = initial(default=3)
        B: Variable = initial(default=0)
        k1: Parameter = assign(default=1)
        k2: Parameter = assign(default=1)

        eq = MassAction(reactants=[2 * A], products=[B], rate=k1 * k2)

    rsim = RebopSimulator(Model)
    p = dict(zip(rsim._sim.compiled.parameters, rsim._sim.create_problem().p))
    assert rsim._get_rebop_rate(Model.eq, p) == 1
    for seed in range(10):
        sol = rsim.solve(upto_t=10, n_points=10, rng=seed)
        assert sol["A"].values[-1] == 1
        assert sol["B"].values[-1] == 1


def test_rebop_n_runs():
    class Model(System):
        A: Variable = initial(default=20)
        B: Variable = initial(default=0)
        k: Parameter = assign(default=0.1)

        eq = MassAction(reactants=[A], products=[B], rate=k)

    rsim = RebopSimulator(Model)
    averaged = rsim.solve(upto_t=30, n_points=30, rng=1, n_runs=200)
    assert "run" not in averaged.dims

    # Same seed gives the same average, and runs are independent of each other.
    repeated = rsim.solve(upto_t=30, n_points=30, rng=1, n_runs=200)
    xr.testing.assert_identical(averaged, repeated)
    single = rsim.solve(upto_t=30, n_points=30, rng=1)
    assert not averaged.identical(single)

    # The average approaches the analytic decay. With 200 runs of 20 molecules the
    # standard error of the mean is below 0.16.
    t = averaged.time.values
    expected_A = 20 * np.exp(-0.1 * t)
    np.testing.assert_allclose(averaged["A"].values, expected_A, atol=0.8)
    np.testing.assert_allclose(averaged["A"] + averaged["B"], 20)

    with raises(ValueError):
        rsim.solve(upto_t=30, n_points=30, n_runs=0)
    with raises(ValueError):
        rsim.solve(upto_t=30, n_runs=2)


def test_constant_species_in_rebop():
    class Model(System):
        G: Parameter = assign(default=100)
        A: Variable = initial(default=1000)

        eq1 = MassAction(reactants=[G], products=[A], rate=50)
        eq2 = MassAction(reactants=[A], products=[G], rate=1)

    compare_rebop_and_ode(Model)


def test_rebop_with_times():
    class Model(System):
        A: Variable = initial(default=100)
        B: Variable = initial(default=0)
        eq = MassAction(reactants=[A], products=[B], rate=1)

    rsim = RebopSimulator(Model)
    expected = rsim.solve(upto_t=5, n_points=10, rng=1)
    timed = rsim.with_times(upto_t=5, n_points=10)
    assert rsim.upto_t is None
    xr.testing.assert_identical(timed.solve(rng=1), expected)

    # stored times survive the other builders
    assert timed.with_values({Model.A: 50}).solve(rng=1).time.size == 11
    assert timed.with_transform([Model.A]).solve(rng=1).time.size == 11

    # solve arguments fall back to the stored times independently
    ds = timed.solve(n_points=3, rng=1)
    assert ds.time.size == 4 and ds.time.values[-1] == 5
    ds = timed.solve(upto_t=2, rng=1)
    assert ds.time.size == 11 and ds.time.values[-1] == 2
    xr.testing.assert_identical(
        rsim.with_times(upto_t=5).solve(n_points=10, rng=1), expected
    )

    with raises(TypeError, match="upto_t"):
        rsim.solve()

    with raises(PintError):
        RebopSimulator(Model).with_times(upto_t=1 * u.s, n_points=2).solve()


def test_events_raise():
    from ... import Event, Independent

    class WithEvent(System):
        t = Independent(default=0)
        A: Variable = initial(default=10)
        k: Parameter = assign(default=1)
        decay = MassAction(reactants=[A], products=[], rate=k)
        stop = Event(t > 1, {k: 0})

    with raises(TypeError, match="stop"):
        RebopSimulator(WithEvent)
