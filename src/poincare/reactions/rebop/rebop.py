import copy
import dataclasses
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import Any, Self

try:
    from rebop import Gillespie
    from rebop.gillespie import RNGLike, SeedLike
except ImportError:
    raise ImportError(
        "Stochastic simulations require the rebop library to be installed"
    )
import numpy as np
import pint
import pint_xarray
import xarray as xr
from symbolite import Real, substitute, translate
from symbolite.impl import libstd
from symbolite.ops import yield_named

from ..._node import Node
from ...compile import depends_on_at_least_one_variable_or_time
from ...simulator import Components, Simulator
from ...solvers import Solution, _transform
from ...types import (
    Constant,
    Equation,
    Event,
    Independent,
    Initial,
    Number,
    Parameter,
    System,
    Variable,
    state_factor,
)
from ..reactions import MassAction, RateLaw, Reactant
from . import _librebop

pint.get_application_registry().force_ndarray_like = False
# When pint-xarray is imported it sets it to true, it can break poincare compilation


class RebopSimulator:
    def __init__(
        self,
        model: type[System],
        /,
    ):
        for eq in model._yield(Equation):
            raise TypeError("Non reaction equations can't be simulated with rebop")
        if events := [str(e) for e in model._yield(Event)]:
            raise TypeError(
                "Events can't be simulated with rebop yet: "
                f"{', '.join(events)}. Use Simulator instead."
            )
        self.model = model
        # rebop evaluates the rate laws itself: piecewise conditions are not locked.
        self._sim = Simulator(model, lock_conditions=False)
        self._sim.compiled = dataclasses.replace(self._sim.compiled, func=None)
        self._variable_map = {
            k: str(k).replace(".", "__") for k in self._sim.used_variables
        }
        # Variables that no reaction changes, such as sizes, are not molecule numbers.
        self._constants = {
            k for k in self._sim.used_variables if k.equation_order is None
        }
        self.upto_t = None
        self.n_points = None

    def with_values(
        self, values: Mapping[Components, Initial], /, *, append: bool = True
    ) -> Self:
        rsim = copy.copy(self)
        rsim._sim = self._sim.with_values(values, append=append)
        return rsim

    def with_transform(
        self,
        transform: Sequence[Real] | Mapping[Hashable, Real] | None = None,
        /,
        *,
        append: bool = False,
    ) -> Self:
        rsim = copy.copy(self)
        rsim._sim = self._sim.with_transform(transform, append=append)
        return rsim

    def with_times(
        self,
        *,
        upto_t: float | pint.Quantity,
        n_points: int | None = None,
    ) -> Self:
        """Return a new simulator that runs until ``upto_t`` and saves ``n_points`` points.

        The arguments have the same meaning and units rules as in :meth:`solve`.
        Each one is used by :meth:`solve` when :meth:`solve` does not receive it,
        independently of the other.
        """
        rsim = copy.copy(self)
        rsim.upto_t = upto_t
        rsim.n_points = n_points
        return rsim

    def _build(self, p: Mapping[Node, float], /):
        rebop = Gillespie()
        for r in self.model._yield(RateLaw):
            rebop_rate = self._get_rebop_rate(r, p)
            rebop.add_reaction(
                rate=rebop_rate,
                reactants=list(self._yield_reactants(r.reactants)),
                products=list(self._yield_reactants(r.products)),
            )
        return rebop

    def _yield_reactants(self, reactants: Iterable[Reactant], /):
        for r in reactants:
            if isinstance(r.variable, Parameter):
                # Constant species are folded into the rate (see _get_rebop_rate)
                continue
            if not r.stoichiometry.is_integer():
                raise NotImplementedError("Only integer stoichiometries are allowed")

            name = self._variable_map[r.variable]
            for _ in range(int(r.stoichiometry)):
                yield name

    def solve(
        self,
        *,
        upto_t: float | pint.Quantity | None = None,
        n_points: int | None = None,
        rng: RNGLike | SeedLike | None = None,
        n_runs: int = 1,
        sparse: bool = True,
        var_names: Iterable[Reactant] | None = None,
    ):
        """Run a stochastic simulation with rebop.

        With ``n_runs > 1``, the simulation is repeated ``n_runs`` times with
        independent random streams drawn from ``rng`` and the average is returned.
        Averaging requires ``n_points`` so that every run shares the same time grid.

        ``upto_t`` and ``n_points`` each fall back to the value set with
        :meth:`with_times` when not given.
        """
        if upto_t is None:
            upto_t = self.upto_t
        if n_points is None:
            n_points = self.n_points
        if upto_t is None:
            raise TypeError("must provide upto_t, here or with with_times.")
        upto_t_dim = getattr(upto_t, "dimensionality", None)
        user_units = getattr(upto_t, "units", None)
        if upto_t_dim != self.model._independent_units:
            raise pint.PintError(
                f"save at dimensionality {upto_t_dim} doesn't match (explicit or implicit) dimensionality of Independent {self.model._independent_units}"
            )

        if isinstance(upto_t, pint.Quantity):
            base_units = upto_t.to_base_units().units
            tmax = upto_t.to_base_units().magnitude
        else:
            base_units = None
            tmax = upto_t

        if n_points is None:
            n_points = 0

        if n_runs < 1:
            raise ValueError(f"n_runs must be a positive integer, got {n_runs}.")
        if n_runs > 1 and n_points == 0:
            raise ValueError(
                "n_points is required when n_runs > 1, so that all runs share the same time points."
            )

        if var_names is not None:
            var_names = [self._variable_map[v.variable] for v in var_names]

        self._check_copy_numbers()
        problem = self._sim.create_problem()
        states = dict(zip(self._sim.used_variables, problem.y))
        constants = {k: float(states[k]) for k in self._constants}
        # The product of a concentration and a volume can be just below an integer.
        y = {
            self._variable_map[k]: int(round(v, 6))
            for k, v in states.items()
            if k not in constants
        }
        p = dict(zip(self._sim.compiled.parameters, problem.p))
        rebop = self._build(p | constants)
        # A single generator gives each run an independent random stream, even when
        # rng is an integer seed.
        rng = np.random.default_rng(rng)
        init = y
        ys = []
        for _ in range(n_runs):
            ds = rebop.run(
                init,
                tmax=tmax,
                nb_steps=n_points,
                rng=rng,
                sparse=sparse,
                var_names=var_names,
            )
            # Apply transform, with the variables in the same order as the state.
            t = ds["time"].values
            solved_y = np.array(
                [
                    np.full(t.shape, constants[k]) if k in constants else ds[name]
                    for k, name in self._variable_map.items()
                    if k in constants or name in ds
                ]
            )
            sol = Solution(t, solved_y)
            solution = _transform(problem=problem, solution=sol)
            ys.append(solution.y)
        y = ys[0] if n_runs == 1 else np.mean(ys, axis=0)

        ds = xr.Dataset(
            {
                k: xr.DataArray(
                    data=x * s.magnitude, dims="time", coords={"time": t}
                ).pint.quantify(s.units, pint_xarray.setup_registry(s.units._REGISTRY))
                if isinstance(s, pint.Quantity)
                else xr.DataArray(data=x * s, dims="time", coords={"time": t})
                for k, s, x in zip(
                    self._sim.transform.output.keys(), problem.scale, y.T
                )
            }
        )

        for s in problem.scale:
            if isinstance(s, pint.Quantity):
                s.units._REGISTRY.force_ndarray_like = False
        if user_units is not None:
            pint_xarray.setup_registry(user_units._REGISTRY)
            ds = ds.pint.quantify({"time": base_units})
            ds = ds.pint.to({"time": user_units})
            user_units._REGISTRY.force_ndarray_like = False
        return ds

    def _check_copy_numbers(self):
        """Raise if a variable's initial value is not a dimensionless copy number.

        Values are passed to rebop as their magnitude in base units, so an
        amount of substance (e.g. ``u.molecule``, ``u.mol``) would silently
        become a tiny number of moles that rounds to 0 copies. Dimensionless
        units such as ``u.count`` are accepted. Transform outputs may have
        units, so only the variables are checked.
        """
        states = self._sim.with_transform(None).create_problem().states
        for name, value in zip(self._sim.used_variables, states):
            if name in self._constants:
                continue
            if isinstance(value, pint.Quantity) and not value.dimensionless:
                raise pint.DimensionalityError(
                    value.units,
                    "dimensionless",
                    extra_msg=(
                        f" for the initial value of {name}. Stochastic simulation "
                        "needs copy numbers: use plain numbers or u.count."
                    ),
                )

    def _get_rebop_rate(self, r: RateLaw, p: Mapping[Node, Number]) -> Number | str:
        """Rate in molecules/time, as a function of the numbers of molecules.

        It is a number for mass action, as rebop multiplies it by the reactants.
        """
        law = r.rate_law
        if r.concentration and r.size is not None:
            law = law * r.size

        constants = {k: v for k, v in p.items() if isinstance(k, Variable)}
        if isinstance(r, MassAction) and not depends_on_at_least_one_variable_or_time(
            substitute(r.rate, constants)
        ):
            one_molecule = self._replace_values(law, p, lambda name: 1)
            return float(translate(one_molecule, libstd))

        translated = translate(self._replace_values(law, p, Real), _librebop)
        return getattr(translated, "text", translated)

    def _replace_values(
        self,
        expr: Any,
        p: Mapping[Node, Number],
        molecules: Callable[[str], Real | Number],
    ) -> Any:
        """Replace parameters by their values, and species by numbers of molecules."""

        def value(named):
            if named in p:
                return p[named]
            match named:
                case Independent():
                    raise TypeError("Rates that depend on time can't be simulated")
                case Variable():
                    # A concentration is the number of molecules over the volume.
                    factor = replace_values(state_factor(named))
                    return molecules(self._variable_map[named]) / factor
                case Constant():
                    return get_by_name(p, named)
                case Parameter():
                    return replace_values(named.default)
            return named

        def replace_values(expr):
            if not isinstance(expr, Real):
                return expr
            return substitute(expr, {x: value(x) for x in yield_named(expr)})

        return replace_values(expr)


def get_by_name(dict: Mapping[Node, Any], item: Node) -> Any:
    for k, v in dict.items():
        if k.name == item.name:
            return v
    raise KeyError("No key matches item's name")
