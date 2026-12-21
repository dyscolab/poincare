from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import singledispatch
from types import ModuleType
from typing import Any, Self

import pint
from symbolite import Real
from symbolite.abstract import real
from symbolite.core.call import Call, CallInfo
from symbolite.core.function import UserFunction
from symbolite.core.symbolite_object import get_symbolite_info
from symbolite.core.value import ValueInfo
from symbolite.ops import substitute, translate, traversal

from .. import units
from .._node import Node, NodeMapper, _ClassInfo
from .._utils import class_and_instance_method
from ..types import (
    Equation,
    EquationGroup,
    Initial,
    Parameter,
    System,
    Variable,
    get_default,
)


@singledispatch
def compensate_volume(
    v: Variable, rhs: Real | Initial, reaction_is_concentration: bool
) -> Real | Initial:
    return rhs


@singledispatch
def make_concentration(v: Variable) -> Real:
    return v


@singledispatch
def get_size(v: Variable) -> Real | None:
    """Size of the place that contains a variable, or None if it is not in one.

    A rate in concentration/time multiplied by it is a rate in amount/time.
    """
    return None


as_concentration = UserFunction("as_concentration", output_type=Real)
"""Concentration of a species in the rate of a RateLaw.

A species is used in a rate law as it is declared, which can be as an amount. This
gives its concentration in both cases, so a System can be used with any species.
"""


def _replace_concentrations(expr: Any) -> Any:
    def replace_call(node: Any) -> Any:
        if not isinstance(node, Real):
            return traversal.KEEP
        call = get_symbolite_info(node).value
        if not isinstance(call, Call):
            return traversal.KEEP
        info = get_symbolite_info(call)
        if info.func is not as_concentration:
            return traversal.KEEP
        (species,) = info.args
        if isinstance(species, Reactant):
            species = species.variable
        return make_concentration(species)

    return traversal.transform(expr, replace_call)


def as_real(value) -> Real:
    if isinstance(value, Real):
        return value
    else:
        return Real(value)


class Reactant(Node, Real):
    """A species taking part in a reaction with a given stoichiometry.

    The species is usually a `Variable`. A `Parameter` acts as a constant
    species: it enters the rate law but has no equation of its own.
    """

    def __init__(
        self,
        variable: Variable | Parameter | Initial,
        stoichiometry: float = 1,
    ):
        super().__init__()
        if not isinstance(variable, Variable | Parameter):
            variable = Variable(initial=variable)
        self.variable = variable  # TODO: define interface for accessing variable
        self.stoichiometry = stoichiometry

    def __set_name__(self, cls: Node, name: str):
        super().__set_name__(cls, name)
        if self.variable.name == "":
            self.variable.__set_name__(self, name)

    def _copy_from(self, parent: Node) -> Self:
        variable = self.variable._copy_from(parent)
        return Reactant(variable, self.stoichiometry)

    def __set__(self, obj, value: Initial | Self):
        if isinstance(value, Initial):
            reactant = reaction_initial(default=value)
        else:
            try:
                reactant = Reactant.from_mul(value)
            except TypeError:
                raise TypeError(f"unexpected type {type(value)} for {self.name}")
            else:
                reactant.stoichiometry *= self.stoichiometry
        self.variable.__set__(reactant, reactant.variable)
        super().__set__(obj, reactant)

    def __hash__(self):
        return hash((self.variable, self.stoichiometry))

    def __eq__(self, other: Self):
        if other.__class__ is not self.__class__:
            return NotImplemented
        return (self.variable, self.stoichiometry) == (
            other.variable,
            other.stoichiometry,
        )

    @class_and_instance_method
    def _yield[T](
        self,
        type: type[T],
        /,
        *,
        exclude: _ClassInfo = (),
        recursive: bool = True,
    ) -> Iterator[T]:
        if isinstance(self.variable, type) and not isinstance(self.variable, exclude):
            yield self.variable
        yield from super()._yield(type, exclude=exclude, recursive=recursive)

    @classmethod
    def from_mul(cls, expr: Real, parent: Node | None = None):
        match expr:
            case Variable() | Parameter() as var:
                new = Reactant(var, 1)
                if parent is not None:
                    new.__class__.__base__.__set_name__(new, parent, var.name)
                return new
            case Reactant() as rvar:
                if parent is None or rvar.parent is not None or rvar.name != "":
                    return rvar
                # A bare Reactant(...), created outside a System namespace,
                # must belong to the reaction like the cases above,
                # so that _copy_from rebuilds it in subsystems.
                new = Reactant(rvar.variable, rvar.stoichiometry)
                new.__class__.__base__.__set_name__(new, parent, rvar.variable.name)
                return new

            case Real(
                __symbolite_info__=ValueInfo(
                    value=Call(
                        __symbolite_info__=CallInfo(
                            func=real.mul,
                            args=(
                                int(st2) | float(st2),
                                Reactant() as rvar,
                            )
                            | (
                                Reactant() as rvar,
                                int(st2) | float(st2),
                            ),
                        )
                    )
                )
            ):
                # rvar.stoichiometry *= (
                #     st2  # TODO: would it be better for a new reactant to be created?
                # )
                # return rvar
                new = Reactant(rvar.variable, st2 * rvar.stoichiometry)
                if parent is not None:
                    new.__class__.__base__.__set_name__(new, parent, rvar.name)
                return new

            case Real(
                __symbolite_info__=ValueInfo(
                    value=Call(
                        __symbolite_info__=CallInfo(
                            func=real.mul,
                            args=(
                                int(st) | float(st),
                                Variable() | Parameter() as var,
                            ),
                        )
                        | (
                            Variable() | Parameter() as var,
                            int(st) | float(st),
                        ),
                    )
                )
            ):
                new = Reactant(var, st)
                if parent is not None:
                    new.__class__.__base__.__set_name__(new, parent, var.name)
                return new

            case _:
                raise TypeError


def reaction_initial(
    *, default: Initial | None = None, stoichiometry: int = 1, init: bool = True
) -> Reactant:
    """Creates an ReactionVariable with a default initial condition."""
    return Reactant(variable=default, stoichiometry=stoichiometry)


@translate.register
def translate_reaction_variable(obj: Reactant, libsl: ModuleType) -> Any:
    return translate(obj.variable, libsl)


@get_default.register
def get_default_reactant(node: Reactant) -> Initial | None:
    return get_default(node.variable)


@units.strip_node.register
def strip_reactant(node: Reactant, stripper: units.UnitStripper) -> Reactant:
    return Reactant(stripper.get(node.variable), node.stoichiometry)


def _strip_reactants(
    reactants: Sequence[Reactant], reaction: "RateLaw", stripper: units.UnitStripper
) -> list[Reactant]:
    return [
        strip_reactant(r, stripper) if r.parent == reaction else stripper.get(r)
        for r in reactants
    ]


@dataclass
class RateLaw(EquationGroup):
    """A RateLaw reaction contains a set of equations transforming
    reactants into products with a given rate law.

    Given:
        - `x, y: Variable`
        - `k: float`

    Then:
        `Reaction(reactants=[2 * x], products=[y], rate_law=k)`

    will contain two equations:
        - `dx/dt = -2 * k`
        - `dy/dt = +k`

    The rate is a concentration/time, so if the variables are in places with a size
    (see `get_size`) it must be the same one. Use `AbsoluteRateLaw` otherwise.
    """

    def __init__(
        self,
        *,
        reactants: Sequence[Real],
        products: Sequence[Real],
        rate_law: float | Real,
        concentration: bool = True,
    ):
        self.reactants = tuple(Reactant.from_mul(x, parent=self) for x in reactants)
        self.products = tuple(Reactant.from_mul(x, parent=self) for x in products)
        self._rate_law = (
            Parameter(default=rate_law)
            if isinstance(rate_law, (pint.Quantity, pint.Unit))
            else rate_law
        )  # Symbolite can't compile equations if they have explicit units, so if it has units rate_law must be extracted as a Parameter
        self.concentration = concentration

    @property
    def rate_law(self) -> Real | Initial:
        return _replace_concentrations(self._rate_law)

    def _copy_from(self, parent: System):
        mapper = NodeMapper(parent)
        new = self.__class__(
            reactants=[
                Reactant(substitute(v.variable, mapper), v.stoichiometry)
                if v.parent == self
                else substitute(v, mapper)
                for v in self.reactants
            ],
            products=[
                Reactant(substitute(v.variable, mapper), v.stoichiometry)
                if v.parent == self
                else substitute(v, mapper)
                for v in self.products
            ],
            rate_law=substitute(self._rate_law, mapper),
        )
        new.concentration = self.concentration
        return new

    @property
    def equations(self) -> Sequence[Equation]:
        # They depend on where the variables are, which is not known until the
        # classes that contain the reaction are complete.
        return tuple(self._yield_equations())

    @property
    def size(self) -> Real | None:
        """Size of the place where all the variables are, or None if they have none.

        Raises a ValueError if a rate in concentration/time is not well defined.
        """
        variables = {
            r.variable
            for r in (*self.reactants, *self.products)
            if isinstance(r.variable, Variable)
        }
        sizes = {v: get_size(v) for v in sorted(variables, key=str)}
        different: list[Real] = []
        for size in sizes.values():
            if size is not None and not any(size is x for x in different):
                different.append(size)
        if len(different) == 0:
            return None
        if len(different) > 1:
            places = ", ".join(f"{v} in {s}" for v, s in sizes.items() if s is not None)
            raise ValueError(
                f"{self.name}: a {type(self).__name__} is a concentration/time, but its "
                f"species are in places with different sizes ({places}). Use {self._absolute}, "
                "whose rate is an amount/time."
            )
        (size,) = different
        without = [v for v, s in sizes.items() if s is None]
        if len(without) > 0 and any(
            s is not None and make_concentration(v) is not v for v, s in sizes.items()
        ):
            raise ValueError(
                f"{self.name}: {', '.join(map(str, without))} is not in a place "
                f"with a size, but other species are amounts in {size}. Declare it as a "
                f"species there, or use {self._absolute}, whose rate is an amount/time."
            )
        return size

    _absolute = "AbsoluteRateLaw"

    def _yield_equations(self) -> Iterator[Equation]:
        if self.concentration:
            _ = self.size  # raises if the rate is not well defined

        species_stoich: dict[Variable, float] = defaultdict(float)
        for r in self.reactants:
            species_stoich[r.variable] -= r.stoichiometry
        for p in self.products:
            species_stoich[p.variable] += p.stoichiometry

        for s, st in species_stoich.items():
            if not isinstance(s, Variable):
                # Constant species (Parameter) have no equation
                continue
            yield (
                s.derive()
                << compensate_volume(
                    s, st * self.rate_law, reaction_is_concentration=self.concentration
                )
            )

    def __set_name__(self, cls: Node, name: str):
        if cls is not None:
            if (
                isinstance(self.rate_law, Parameter)
                and getattr(self.rate_law, "name", "") == ""
            ):
                try:
                    if issubclass(cls, System):
                        setattr(cls, f"_{name}_rate_law", self.rate_law)
                except TypeError:
                    pass
                self.rate_law.__set_name__(cls=cls, name=f"_{name}_rate_law")
            super().__set_name__(cls, name)
        else:
            Node.__set_name__(self, cls, name)


class AbsoluteRateLaw(RateLaw):
    """A RateLaw whose rate is an amount/time.

    Its reactants and products can be in places with different sizes.
    """

    def __init__(
        self,
        *,
        reactants: Sequence[Real],
        products: Sequence[Real],
        rate_law: float | Real,
    ):
        super().__init__(
            reactants=reactants,
            products=products,
            rate_law=rate_law,
            concentration=False,
        )


class MassAction(RateLaw):
    """A MassAction reaction contains a set of equations transforming
    reactants into products with a given rate.
    The reaction's rate law is the product of the rate
    and the reactants raised to their stoichiometric coefficient.

    Given:
        - `x, y: Variable`
        - `k: float`

    Then:
        `Reaction(reactants=[2 * x], products=[y], rate_law=k)`

    will contain two equations:
        - `dx/dt = -2 * k * x**2`
        - `dy/dt = +k * x**2`

    The rate is a concentration/time, as in RateLaw. Use `AbsoluteMassAction` for
    reactions between places with different sizes.
    """

    _absolute = "AbsoluteMassAction"

    def __init__(
        self,
        *,
        reactants: Sequence[Real],
        products: Sequence[Real],
        rate: float | Real,
    ):
        self.reactants = tuple(Reactant.from_mul(x, parent=self) for x in reactants)
        self.products = tuple(Reactant.from_mul(x, parent=self) for x in products)
        self.rate = (
            Parameter(default=rate)
            if isinstance(rate, (pint.Quantity, pint.Unit))
            else rate
        )  # Symbolite can't compile equations if they have explicit units, so if it has units rate must be extracted as a Parameter
        self.concentration = True

    @property
    def rate_law(self):
        rate = self.rate
        for r in self.reactants:
            rate *= make_concentration(r.variable) ** r.stoichiometry
        return (
            Parameter(default=rate)
            if isinstance(rate, (pint.Quantity, pint.Unit))
            else rate
        )

    def _copy_from(self, parent: System):
        mapper = NodeMapper(parent)
        new = self.__class__(
            reactants=[
                Reactant(substitute(v.variable, mapper), v.stoichiometry)
                if v.parent == self
                else substitute(v, mapper)
                for v in self.reactants
            ],
            products=[
                Reactant(substitute(v.variable, mapper), v.stoichiometry)
                if v.parent == self
                else substitute(v, mapper)
                for v in self.products
            ],
            rate=substitute(self.rate, mapper),
        )
        return new

    def __set_name__(self, cls: Node, name: str):
        if cls is not None:
            if (
                isinstance(self.rate, Parameter)
                and getattr(self.rate, "name", "") == ""
            ):
                try:
                    if issubclass(cls, System):
                        setattr(cls, f"_{name}_rate_law", self.rate)
                except TypeError:
                    pass
                self.rate.__set_name__(cls=cls, name=f"_{name}_rate_law")
            super().__set_name__(cls, name)
        else:
            Node.__set_name__(self, cls, name)


class AbsoluteMassAction(MassAction):
    """A MassAction whose rate is an amount/time.

    It depends on the concentrations of the reactants, each one in its own volume, so
    reactants and products can be in different places. For a passive exchange, `rate`
    is the permeability times the contact area.
    """

    def __init__(
        self,
        *,
        reactants: Sequence[Real],
        products: Sequence[Real],
        rate: float | Real,
    ):
        super().__init__(reactants=reactants, products=products, rate=rate)
        self.concentration = False


@units.strip_node.register
def strip_rate_law(node: RateLaw, stripper: units.UnitStripper) -> RateLaw:
    new = node.__class__(
        reactants=_strip_reactants(node.reactants, node, stripper),
        products=_strip_reactants(node.products, node, stripper),
        rate_law=stripper.substitute(node._rate_law),
    )
    new.concentration = node.concentration
    return new


@units.strip_node.register
def strip_mass_action(node: MassAction, stripper: units.UnitStripper) -> MassAction:
    return node.__class__(
        reactants=_strip_reactants(node.reactants, node, stripper),
        products=_strip_reactants(node.products, node, stripper),
        rate=stripper.substitute(node.rate),
    )
