from __future__ import annotations

import copy
import numbers
from collections import ChainMap
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pint
import pint_xarray
import xarray as xr
from numpy.typing import ArrayLike
from scipy_events import Events
from symbolite import Real
from symbolite.core.value import Value
from symbolite.ops import count_named, traversal

from . import solvers
from ._node import Node
from ._utils import eval_content
from .compile import (
    RHS,
    Backend,
    CompiledEvent,
    SystemCompiler,
    Transform,
    compile_transform,
    depends_on_at_least_one_variable_or_time,
)
from .types import (
    Array1d,
    Constant,
    Derivative,
    Initial,
    Number,
    Parameter,
    System,
    Variable,
)
from .units import try_eval_units

if TYPE_CHECKING:
    import ipywidgets

pint.get_application_registry().force_ndarray_like = False
# When pint-xarray is imported it sets it to true, it can break poincare compilation

Components = Constant | Parameter | Variable | Derivative


@dataclass
class Problem:
    rhs: RHS
    t: tuple[float, float]
    y: Array1d
    p: Array1d
    transform: Transform
    scale: Sequence[Number | pint.Quantity[Any]]
    events: Sequence[CompiledEvent] = ()
    "Events of the system, compiled to functions of (t, y, p)."
    mode_init: Callable[[float, Array1d, Array1d], Array1d] | None = None
    "Recomputes the modes of locked conditions, at t0 and after every change."


def rescale(q: Number | pint.Quantity[Any]) -> Number:
    if isinstance(q, pint.Quantity):
        return q.to_base_units().magnitude
    else:
        return q


def get_scale(q: Number | pint.Quantity) -> Number | pint.Quantity:
    if isinstance(q, pint.Quantity):
        unit = q.units
        scale = (1 / unit).to_base_units().magnitude
        return scale * unit
    else:
        return 1


def _eval_units(value: Any) -> Any:
    """Evaluate expressions to find their units. Other values are returned as they are."""
    if not isinstance(value, Real):
        return value
    try:
        return try_eval_units(value)
    except (ArithmeticError, ValueError):
        # The defaults cannot be evaluated, but the simulation may replace them.
        return None


def _required(content: Mapping[Any, Any], roots: Iterable[Any]) -> set[Any]:
    """Keys of ``content`` reachable from ``roots`` through the components their values use."""
    required = set()
    stack = [k for k in roots if k in content]
    while stack:
        key = stack.pop()
        if key in required:
            continue
        required.add(key)
        value = content[key]
        if value is None or isinstance(value, Number | pint.Quantity):
            continue
        stack.extend(
            x for x in count_named(value) if isinstance(x, Node) and x in content
        )
    return required


def _exact_to_float(value: Any) -> Any:
    """Convert integers and fractions, which numerical libraries do not handle well.

    NumPy raises for negative powers of integers and for functions of fractions,
    and large powers of integers overflow.
    """
    if isinstance(value, numbers.Rational) and not isinstance(value, bool):
        return float(value)
    return traversal.KEEP


class Simulator:
    def __init__(
        self,
        system: System | type[System],
        /,
        *,
        backend: Backend = "numpy",
        lock_conditions: bool = True,
    ):
        """Compile a system for simulation.

        With ``lock_conditions`` (the default), every condition of a piecewise
        expression that depends on time or the state is evaluated only at events,
        so the solver never steps across the discontinuity. With False, the
        conditions are evaluated in every step.
        """
        self.model = system
        compiler = SystemCompiler(
            self.model, backend=backend, lock_conditions=lock_conditions
        )
        self.compiled = compiler.compiled
        self.transform = self._compile_transform(None)
        self.values = {}
        self.solver = solvers.LSODA()
        self.t_span = None
        self.save_at = None

    def with_values(
        self, values: Mapping[Components, Initial], /, *, append: bool = True
    ) -> Simulator:
        sim = copy.copy(self)
        sim.values = values if not append else self.values | values
        return sim

    def with_solver(self, solver: solvers.Solver, /) -> Simulator:
        sim = copy.copy(self)
        sim.solver = solver
        return sim

    def with_times(
        self,
        *,
        t_span: tuple[float, float] | pint.Quantity | None = None,
        save_at: ArrayLike | None = None,
    ) -> Simulator:
        """Return a new simulator that integrates over ``t_span`` and saves at ``save_at``."""
        if t_span is None and save_at is None:
            raise TypeError("must provide t_span and/or save_at.")
        sim = copy.copy(self)
        sim.t_span = t_span
        sim.save_at = save_at
        return sim

    def with_transform(
        self,
        transform: Sequence[Value] | Mapping[Hashable, Value] | None = None,
        /,
        *,
        append: bool = False,
    ) -> Simulator:
        sim = copy.copy(self)
        sim.transform = sim._compile_transform(transform, append)
        return sim

    def _compile_transform(
        self,
        transform: Sequence[Value] | Mapping[Hashable, Value] | None,
        append: bool = False,
    ):
        if isinstance(transform, Sequence):
            transform = {str(x): x for x in transform}
        if append and transform is not None:
            transform = transform | {str(v): v for v in self.compiled.variables}
        return compile_transform(self.model, self.compiled, transform)

    def _eval(self, content: Mapping[Any, Any]) -> dict[Any, Any]:
        """Evaluate initial values, parameters and outputs to numbers or quantities."""
        assert self.compiled.libsl is not None
        return eval_content(
            {k: traversal.transform(v, _exact_to_float) for k, v in content.items()},
            self.compiled.libsl,
            is_root=lambda x: isinstance(x, Number | pint.Quantity),
            is_dependency=lambda x: isinstance(x, Node),
        )

    def create_problem(
        self,
        *,
        t_span: tuple[float, float] = (0, np.inf),
        transform: Sequence[Value] | Mapping[Hashable, Value] | None = None,
    ):
        if transform is None:
            compiled_transform = self.transform
        else:
            compiled_transform = self._compile_transform(transform)

        values = {}
        for k, v in self.values.items():
            if k in self.compiled.hidden:
                raise ValueError(f"{k} is generated by the compiler")
            k = self.compiled.aliases.get(k, k)
            if k in self.compiled.algebraic and not (
                depends_on_at_least_one_variable_or_time(self.compiled.mapper[k])
            ):
                raise ValueError(
                    f"{k} depends on components that events change. "
                    "Change those components instead, or recompile."
                )
            values[k] = v

        if any(
            depends_on_at_least_one_variable_or_time(self.compiled.mapper[k])
            or depends_on_at_least_one_variable_or_time(v)
            for k, v in values.items()
            # Initial values are not compiled, so they can depend on variables.
            if isinstance(k, Parameter | Constant)
        ):
            raise ValueError("must recompile to change time-dependent assignments")

        for k, v in values.items():
            default = self.compiled.mapper[k]
            match [_eval_units(v), _eval_units(default)]:
                case [pint.Quantity() as q1, pint.Quantity() as q2]:
                    if not q1.is_compatible_with(q2):
                        raise pint.DimensionalityError(
                            q1.units, q2.units, extra_msg=f" for {k}"
                        )
                case [pint.Quantity() as q, _] | [_, pint.Quantity() as q]:
                    if not q.dimensionless:
                        raise pint.DimensionalityError(
                            q.units, pint.Unit("dimensionless"), extra_msg=f" for {k}"
                        )

        content = ChainMap(
            values,
            self.compiled.mapper,
            compiled_transform.output,
            {self.compiled.independent[0]: t_span[0]},
        )

        def only_required():
            # Only components the problem uses need a value: the state, the
            # parameters of the equations, the outputs, and what their values use.
            required = _required(
                content,
                (
                    self.compiled.independent[0],
                    *self.compiled.variables,
                    *compiled_transform.parameters,
                    *compiled_transform.output,
                ),
            )
            missing = sorted((k for k in required if content[k] is None), key=str)
            if len(missing) > 0:
                names = ", ".join(map(str, missing))
                raise TypeError(
                    f"Missing initial value for {names}. "
                    "Add initial values with Simulator.with_values()."
                )
            return {k: content[k] for k in required}

        # Work out which components are required only when some component has no
        # value or cannot be evaluated, since it may be one that nothing uses.
        if any(v is None for v in content.values()):
            result = self._eval(only_required())
        else:
            try:
                result = self._eval(content)
            except (ArithmeticError, ValueError):
                result = self._eval(only_required())

        y0 = np.fromiter(
            map(rescale, (result[k] for k in self.compiled.variables)),
            dtype=float,
            count=len(self.compiled.variables),
        )
        p0 = np.fromiter(
            map(rescale, (result[k] for k in compiled_transform.parameters)),
            dtype=float,
            count=len(compiled_transform.parameters),
        )
        scale = [get_scale(result[k]) for k in compiled_transform.output]
        mode_init = self.compiled.mode_init
        if mode_init is not None:
            p0 = mode_init(t_span[0], y0, p0)
        return Problem(
            rhs=self.compiled.func,
            t=t_span,
            y=y0,
            p=p0,
            transform=compiled_transform.func,
            scale=scale,
            events=self.compiled.events,
            mode_init=mode_init,
        )

    def solve(
        self,
        *,
        t_span: tuple[float, float] | None = None,
        save_at: ArrayLike | None = None,  # TODO: maybe allow to be positional?
        events: Sequence[Events] = (),
        check_dimensionality: bool = True,
    ):
        """Integrate the system and return an ``xr.Dataset`` indexed by ``time``.

        ``t_span`` and ``save_at`` each fall back to the value set with
        :meth:`with_times` when not given.
        """
        if t_span is None:
            t_span = self.t_span
        if save_at is None:
            save_at = self.save_at
        save_at_dim = getattr(save_at, "dimensionality", None)
        timescale = 1
        if save_at_dim != self.model._independent_units and check_dimensionality:
            raise pint.PintError(
                f"save at dimensionality {save_at_dim} doesn't match (explicit or implicit) dimensionality of Independent {self.model._independent_units}"
            )
        if isinstance(save_at, pint.Quantity):
            timescale = get_scale(save_at)
            if t_span is not None:
                try:
                    assert t_span.dimensionality == save_at.dimensionality
                    t_span = t_span.to_base_units().magnitude
                except (AttributeError, pint.DimensionalityError):
                    raise pint.PintError(
                        "if save_at is a pint Quantity then t_span must also be ona and have the same dimensionality"
                    )
            save_at = np.asarray(save_at.to_base_units().magnitude)

        elif save_at is not None:
            save_at = np.asarray(save_at)

        if t_span is None:
            if save_at is None:
                raise TypeError("must provide t_span and/or save_at.")
            t_span = (save_at[0], save_at[-1])

        problem = self.create_problem(t_span=t_span)
        dy = problem.rhs(t_span[0], problem.y, problem.p, np.zeros_like(problem.y))
        undefined = [str(v) for v, d in zip(self.compiled.variables, dy) if np.isnan(d)]
        if len(undefined) > 0:
            raise ValueError(
                f"The equations of {', '.join(undefined)} are undefined (NaN) "
                "at the initial values."
            )
        solution = self.solver(problem, save_at=save_at, events=events)

        def _convert(t, y):
            t = t * timescale.magnitude if isinstance(timescale, pint.Quantity) else t
            ds = xr.Dataset(
                {
                    k: xr.DataArray(
                        data=x * s.magnitude, dims="time", coords={"time": t}
                    ).pint.quantify(
                        s.units, pint_xarray.setup_registry(s.units._REGISTRY)
                    )
                    if isinstance(s, pint.Quantity)
                    else xr.DataArray(data=x * s, dims="time", coords={"time": t})
                    for k, s, x in zip(self.transform.output.keys(), problem.scale, y.T)
                }
            )
            for s in problem.scale:
                if isinstance(s, pint.Quantity):
                    s.units._REGISTRY.force_ndarray_like = False
            return ds

        all_ds = []
        if solution is not None and len(solution.t >= 1):
            all_ds.append(_convert(solution.t, solution.y))

        if len(events) > 0:
            ds_events = (
                _convert(t, y).assign(event=i)
                for i, (t, y) in enumerate(zip(solution.t_events, solution.y_events))
            )
            all_ds.extend(ds_events)
        ds = xr.concat(all_ds, "time", data_vars="all")
        if isinstance(timescale, pint.Quantity):
            pint_xarray.setup_registry(timescale.units._REGISTRY)
            ds = ds.pint.quantify({"time": timescale.units})
            timescale.units._REGISTRY.force_ndarray_like = False
        return ds

    def interact(
        self,
        values: Mapping[Components, tuple[float, ...] | ipywidgets.Widget]
        | Sequence[Components] = {},
        *,
        t_span: tuple[float, float] | None = None,
        save_at: ArrayLike | None = None,
        func: Callable[[xr.Dataset], Any] = lambda ds: ds.to_dataframe().plot(),
    ):
        try:
            import ipywidgets
        except ImportError:
            raise ImportError(
                "must install ipywidgets to use interactive."
                " Run `pip install ipywidgets`."
            )

        if len(values) == 0:
            values = self.compiled.mapper
        elif isinstance(values, Sequence):
            values = {k: self.compiled.mapper[k] for k in values}

        name_map = {}
        value_map = {}
        unit_map = {}
        for k, v in values.items():
            unit = 1
            match v:
                case numbers.Real() as default:
                    if v == 0:
                        v = 1
                    min, max = sorted((default / 10, v * 10))
                    widget = ipywidgets.FloatSlider(
                        default,
                        min=min,
                        max=max,
                        step=0.1 * abs(v),
                    )
                case pint.Quantity(magnitude=v, units=unit):
                    min, max = sorted((v / 10, v * 10))
                    widget = ipywidgets.FloatSlider(
                        v, min=min, max=max, step=0.1 * abs(v)
                    )
                case (min, max, step):
                    v = self.compiled.mapper[k]
                    if not isinstance(v, Number):
                        v = None
                    widget = ipywidgets.FloatSlider(v, min=min, max=max, step=step)
                case ipywidgets.Widget():
                    widget = v
                case _:
                    continue

            name = str(k)
            name_map[name] = k
            value_map[name] = widget
            unit_map[name] = unit

        def solve_and_plot(**kwargs):
            result = self.with_values(
                {name_map[k]: v * unit_map.get(k, 1) for k, v in kwargs.items()}
            ).solve(
                t_span=t_span,
                save_at=save_at,
            )
            func(result)

        ipywidgets.interact(solve_and_plot, **value_map)
