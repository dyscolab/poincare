import numpy as np
import pint
from pytest import mark, raises

from ...simulator import Simulator
from ...types import Constant, Parameter, System, Variable, assign, initial
from .. import reactions
from ..reactions import (
    AbsoluteMassAction,
    MassAction,
    RateLaw,
    Reactant,
    as_concentration,
    compensate_volume,
    get_size,
    make_concentration,
    reaction_initial,
)

ureg = pint.UnitRegistry()


def non_instance(model):
    return model


def instance(model):
    return model()


@mark.parametrize("f", [non_instance, instance])
def test_reaction(f):
    class Model(System):
        x: Variable = initial(default=0)
        c: Constant = assign(default=0, constant=True)
        eq1 = RateLaw(reactants=[x], products=[], rate_law=c)
        eq2 = RateLaw(reactants=[], products=[x], rate_law=c)
        eq3 = RateLaw(reactants=[2 * x], products=[3 * x], rate_law=c)

    model: Model = f(Model)
    assert model.x.equation_order == 1
    assert set(model.eq1.equations) == {model.x.derive() << -1 * model.c}
    assert set(model.eq2.equations) == {model.x.derive() << 1 * model.c}
    assert set(model.eq3.equations) == {model.x.derive() << 1 * model.c}


@mark.parametrize("f", [non_instance, instance])
def test_reaction_simulation(f):
    class Model(System):
        x: Variable = initial(default=0)
        c: Constant = assign(default=1, constant=True)
        eq1 = RateLaw(reactants=[x], products=[], rate_law=c)
        eq2 = RateLaw(reactants=[], products=[x], rate_law=c)
        eq3 = RateLaw(reactants=[2 * x], products=[3 * x], rate_law=c)

    model: Model = f(Model)
    assert model.x.equation_order == 1
    assert set(model.eq1.equations) == {model.x.derive() << -1 * model.c}
    assert set(model.eq2.equations) == {model.x.derive() << 1 * model.c}
    assert set(model.eq3.equations) == {model.x.derive() << 1 * model.c}

    sim = Simulator(Model)
    result = sim.solve(save_at=np.linspace(0, 1, 5))

    assert list(result.data_vars) == ["x"]
    p = sim.create_problem().p
    assert sim.compiled.func(0, [2], p, [0]) == np.array([1.0])


@mark.parametrize("f", [non_instance, instance])
def test_mass_action(f):
    class Model(System):
        x: Variable = initial(default=0)
        c: Constant = assign(default=0, constant=True)
        eq1 = MassAction(reactants=[x], products=[], rate=c)
        eq2 = MassAction(reactants=[], products=[x], rate=c)
        eq3 = MassAction(reactants=[2 * x], products=[3 * x], rate=c)

    model: Model = f(Model)
    assert model.x.equation_order == 1
    assert set(model.eq1.equations) == {
        model.x.derive() << -1 * (model.c * (model.x**1))
    }
    assert set(model.eq2.equations) == {model.x.derive() << 1 * model.c}
    assert set(model.eq3.equations) == {
        model.x.derive() << 1 * (model.c * (model.x**2))
    }


@mark.parametrize("f", [non_instance, instance])
def test_mass_action_in_simulator(f):
    class Model(System):
        x: Variable = initial(default=0)
        c: Constant = assign(default=2, constant=True)
        eq1 = MassAction(reactants=[x], products=[], rate=c)
        eq2 = MassAction(reactants=[], products=[x], rate=c)
        eq3 = MassAction(reactants=[2 * x], products=[3 * x], rate=c)

    model: Model = f(Model)
    sim = Simulator(model)
    result = sim.solve(save_at=np.linspace(0, 1, 5))

    assert list(result.data_vars) == ["x"]

    p = sim.create_problem().p
    assert sim.compiled.func(0, [2], p, [0]) == np.array([6.0])


def test_units_in_rate_law():
    class Model(System):
        x: Variable = initial(default=0)
        c: Constant = assign(default=1, constant=True)
        eq1 = RateLaw(reactants=[x], products=[], rate_law=c)
        eq2 = RateLaw(reactants=[], products=[x], rate_law=c)
        eq3 = RateLaw(reactants=[2 * x], products=[3 * x], rate_law=c)

    class UnitModel(System):
        x: Variable = initial(default=0 * ureg.mol)

        eq1 = RateLaw(reactants=[x], products=[], rate_law=1 * ureg.mol / ureg.s)
        eq2 = RateLaw(reactants=[], products=[x], rate_law=1 * ureg.mol / ureg.s)
        eq3 = RateLaw(
            reactants=[2 * x], products=[3 * x], rate_law=1 * ureg.mol / ureg.s
        )

    assert UnitModel._eq1_rate_law.default == 1 * ureg.mol / ureg.s

    sim_1 = Simulator(Model)
    result_1 = np.asarray(sim_1.solve(save_at=np.linspace(0, 10, 10)).to_array())

    sim_2 = Simulator(UnitModel)
    result_2 = np.asarray(
        sim_2.solve(save_at=np.linspace(0, 10, 10) * ureg.s)
        .pint.dequantify()
        .to_array()
    )

    assert np.all(result_1 == result_2)


def test_units_in_mass_action():
    class Model(System):
        x: Variable = initial(default=0)
        c: Constant = assign(default=1, constant=True)
        eq1 = MassAction(reactants=[x], products=[], rate=c)
        eq2 = MassAction(reactants=[], products=[x], rate=c)
        eq3 = MassAction(reactants=[2 * x], products=[3 * x], rate=c)

    class UnitModel(System):
        x: Variable = initial(default=0 * ureg.mol)

        eq1 = MassAction(reactants=[x], products=[], rate=1 / ureg.s)
        eq2 = MassAction(reactants=[], products=[x], rate=1 * ureg.mol / ureg.s)
        eq3 = MassAction(
            reactants=[2 * x], products=[3 * x], rate=1 / ureg.s / ureg.mol
        )

    assert UnitModel._eq2_rate_law.default == 1 * ureg.mol / ureg.s

    sim_1 = Simulator(Model)
    result_1 = np.asarray(sim_1.solve(save_at=np.linspace(0, 1, 10)).to_array())

    sim_2 = Simulator(UnitModel)
    result_2 = np.asarray(
        sim_2.solve(save_at=np.linspace(0, 1, 10) * ureg.s).pint.dequantify().to_array()
    )

    assert np.all(result_1 == result_2)


def test_reactant():
    class Model(System):
        A: Reactant = reaction_initial(default=1)
        B: Reactant = reaction_initial(default=1)
        AB: Reactant = reaction_initial(default=0)

        eq = MassAction(
            reactants=[A, 2 * B],
            products=[AB],
            rate=A.variable ** (1 / 2),
        )

    assert set(Model._yield(Variable)) == {
        Model.A.variable,
        Model.B.variable,
        Model.AB.variable,
    }

    dnsim = Simulator(Model)

    assert set(dnsim.compiled.variables) == {
        Model.A.variable,
        Model.B.variable,
        Model.AB.variable,
    }

    assert np.all(
        dnsim.compiled.func(0, [4, 0, 2], [], [0, 0, 0]) == np.array([-32, 32, -64])
    )

    dnsim.solve(save_at=np.linspace(0, 10, 10))


def test_nested_reactant():
    class DoubleNested(System):
        A: Reactant = reaction_initial(default=1)
        B: Reactant = reaction_initial(default=1)
        AB: Reactant = reaction_initial(default=0)

        eq = MassAction(
            reactants=[A, 2 * B],
            products=[AB],
            rate=A.variable ** (1 / 2),
        )

    class Nested(System):
        A: Reactant = reaction_initial(default=3)
        B: Reactant = reaction_initial(default=0)

        dnested = DoubleNested(A=2)
        eq = RateLaw(reactants=[A], products=[B], rate_law=0.1)

    class Model(System):
        A: Reactant = reaction_initial(default=1)
        B: Reactant = reaction_initial(default=2)

        nested = Nested(A=3 * A)
        eq = MassAction(reactants=[A], products=[B], rate=0.2)

    assert set(Model._yield(Variable)) == {
        Model.A.variable,
        Model.B.variable,
        Model.nested.B.variable,
        Model.nested.dnested.A.variable,
        Model.nested.dnested.B.variable,
        Model.nested.dnested.AB.variable,
    }

    assert Model.nested.A.stoichiometry == 3

    sim = Simulator(Model)

    assert set(sim.compiled.variables) == {
        Model.A.variable,
        Model.B.variable,
        Model.nested.B.variable,
        Model.nested.dnested.A.variable,
        Model.nested.dnested.B.variable,
        Model.nested.dnested.AB.variable,
    }

    sim.solve(save_at=np.linspace(0, 10, 10))


@mark.parametrize("f", [non_instance, instance])
def test_constant_species(f):
    class Model(System):
        G: Parameter = assign(default=2)
        x: Variable = initial(default=0)
        k: Parameter = assign(default=3)
        eq = MassAction(reactants=[2 * G], products=[x], rate=k)

    model: Model = f(Model)
    assert model.eq.reactants[0].variable is model.G
    assert model.eq.reactants[0].stoichiometry == 2
    # Only x has an equation, G only enters the rate law
    assert set(model.eq.equations) == {model.x.derive() << 1.0 * (model.k * model.G**2)}
    assert set(model._yield(Variable)) == {model.x}

    sim = Simulator(Model)
    assert sim.compiled.variables == [Model.x]
    t = np.linspace(0, 1, 5)
    result = sim.solve(save_at=t)
    np.testing.assert_allclose(result["x"], 3 * 2**2 * t, rtol=1e-6)


def test_constant_species_from_parent():
    class Nested(System):
        G: Parameter = assign(default=2)
        x: Variable = initial(default=0)
        eq = MassAction(reactants=[G], products=[x], rate=1)

    class Model(System):
        G: Parameter = assign(default=5)
        nested = Nested(G=G)

    assert Model.nested.eq.reactants[0].variable is Model.G
    t = np.linspace(0, 1, 5)
    result = Simulator(Model).solve(save_at=t)
    np.testing.assert_allclose(result["nested.x"], 5 * t, rtol=1e-6)


def test_reactant_yields_its_species_by_type():
    class Model(System):
        G: Parameter = assign(default=2)
        R: Reactant = Reactant(G)
        X: Reactant = reaction_initial(default=1)

    assert set(Model._yield(Variable)) == {Model.X.variable}
    assert set(Model._yield(Parameter)) == {Model.G}
    assert set(Model._yield(Parameter | Variable)) == {Model.G, Model.X.variable}


def test_bare_reactant_in_subsystem():
    class Sub(System):
        a: Variable = initial(default=0)
        b: Variable = initial(default=0)
        r = MassAction(reactants=[Reactant(a, 2)], products=[b], rate=1)

    class Model(System):
        x: Variable = initial(default=1)
        y: Variable = initial(default=0)
        sub = Sub(a=x, b=y)

    (reactant,) = Model.sub.r.reactants
    assert reactant.variable is Model.x
    assert reactant.stoichiometry == 2


class Place(System, abstract=True):
    """A place with a size, as the compartments of simbio."""


class Molecule(Variable):
    """An amount in the Place that contains it."""


@get_size.register
def get_size_molecule(v: Molecule):
    return v.parent.size


@make_concentration.register
def make_concentration_molecule(v: Molecule):
    return v / v.parent.size


@compensate_volume.register
def compensate_volume_molecule(v: Molecule, rhs, reaction_is_concentration: bool):
    return rhs * v.parent.size if reaction_is_concentration else rhs


def _exchange(law, **kwargs):
    class Outside(Place):
        size: Parameter = assign(default=10)
        x: Molecule = Molecule(initial=10)

    class Inside(Place):
        size: Parameter = assign(default=1)
        x: Molecule = Molecule(initial=0)

    class Model(System):
        outside = Outside()
        inside = Inside()
        enter = law(reactants=[outside.x], products=[inside.x], **kwargs)
        leave = law(reactants=[inside.x], products=[outside.x], **kwargs)

    return Model


def test_absolute_mass_action_between_places():
    times = np.linspace(0, 10, 5)
    ds = Simulator(_exchange(AbsoluteMassAction, rate=2)).solve(save_at=times)
    np.testing.assert_allclose(ds["outside.x"] + ds["inside.x"], 10)
    # The concentrations become equal, not the amounts.
    np.testing.assert_allclose(ds["inside.x"][-1], ds["outside.x"][-1] / 10, rtol=1e-3)


@mark.parametrize(
    "law, kwargs, absolute",
    [
        (MassAction, {"rate": 1}, "AbsoluteMassAction"),
        (RateLaw, {"rate_law": 1}, "AbsoluteRateLaw"),
    ],
)
def test_relative_rate_between_places(law, kwargs, absolute):
    with raises(ValueError, match=f"different sizes .* Use {absolute}"):
        _exchange(law, **kwargs)
    _exchange(getattr(reactions, absolute), **kwargs)


def test_relative_rate_with_a_variable_outside_of_places():
    with raises(ValueError, match="y is not in a place with a size"):

        class Model(Place):
            size: Parameter = assign(default=2)
            x: Molecule = Molecule(initial=1)
            y: Variable = initial(default=0)
            r = MassAction(reactants=[x], products=[y], rate=1)


def test_as_concentration():
    class Model(Place):
        size: Parameter = assign(default=2)
        x: Molecule = Molecule(initial=1)
        y: Molecule = Molecule(initial=0)
        r = RateLaw(reactants=[x], products=[y], rate_law=3 * as_concentration(x))

    class Plain(System):
        x: Variable = initial(default=1)
        y: Variable = initial(default=0)
        r = RateLaw(reactants=[x], products=[y], rate_law=3 * as_concentration(x))

    times = np.linspace(0, 1, 3)
    np.testing.assert_allclose(
        Simulator(Model).solve(save_at=times)["x"],
        Simulator(Plain).solve(save_at=times)["x"],
        rtol=1e-6,
    )
