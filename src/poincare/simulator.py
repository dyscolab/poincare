from __future__ import annotations

import copy
import itertools
import numbers
from collections import ChainMap
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pint
import pint_xarray
import xarray as xr
from numpy.typing import ArrayLike
from scipy_events import Events
from symbolite import Real
from symbolite.core.function import UserFunction
from symbolite.core.value import Value
from symbolite.ops import count_named, traversal, yield_named

from . import solvers
from ._added_events import RecompileNeeded, add_events
from ._events import piecewise_info
from ._node import Node
from ._utils import eval_content
from .compile import (
    RHS,
    Backend,
    Compiled,
    CompiledEvent,
    SystemCompiler,
    Transform,
    compile_transform,
    depends_on_at_least_one_variable_or_time,
    variable_of,
)
from .types import (
    Array1d,
    Constant,
    Derivative,
    Event,
    Independent,
    Initial,
    Number,
    Parameter,
    System,
    Variable,
    state_factor,
)
from .units import select_quantity, try_eval_units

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
    event_roots: Callable[[Array1d], Sequence[Array1d]] | None = None
    "Times where each event can cross, or None if some depend on the solution."
    event_changes: Mapping[str, Iterable[Components]] = field(default_factory=dict)
    "Components that each event of the system changes, by name, for errors."
    values: Sequence[Number | pint.Quantity[Any]] = ()
    "Initial value of each variable, with its units."
    states: Sequence[Number | pint.Quantity[Any]] = ()
    "Initial value of each state, with its units. y has them in base units."
    factors: Array1d | None = None
    """Factor between each variable and its state at the initial time (see
    ``types.state_factor``), in base units. None if every state is the variable."""

    def state_atol(self, atol: float | Array1d) -> float | Array1d:
        """Absolute tolerance of the states, from that of the variables."""
        return atol if self.factors is None else np.abs(self.factors) * atol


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


def _atol_of_variables(
    atol: pint.Quantity | Mapping[Variable | Derivative, Number | pint.Quantity],
    variables: Sequence[Variable | Derivative],
    problem: Problem,
    *,
    default: float | Array1d,
) -> Array1d:
    """Absolute tolerance of each variable in base units."""

    def same_units(q: Number | pint.Quantity, value: Number | pint.Quantity) -> bool:
        if isinstance(value, pint.Quantity):
            return value.is_compatible_with(q)
        return not isinstance(q, pint.Quantity) or q.dimensionless

    out = np.array(np.broadcast_to(default, len(variables)), dtype=float)
    if isinstance(atol, pint.Quantity):
        compatible = [same_units(atol, value) for value in problem.values]
        if not any(compatible):
            raise ValueError(f"no variable has units compatible with atol = {atol}")
        out[compatible] = rescale(atol)
        return out

    for i, (variable, value) in enumerate(zip(variables, problem.values)):
        if variable in atol:
            q = atol[variable]
            if not same_units(q, value):
                raise ValueError(
                    f"the atol of {variable}, {q}, has other units than its value, {value}"
                )
            out[i] = rescale(q)
    return out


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
        self._base_compiler = SystemCompiler(
            self.model, backend=backend, lock_conditions=lock_conditions
        )
        # Compiler of the current equations: another one if with_events recompiles.
        self._compiler = self._base_compiler
        self.compiled = self._compiler.compiled
        self._transform_args = (None, False)
        self.transform = self._compile_transform(None)
        self._added_events: dict[str, Event] = {}
        self.values = {}
        self.solver = solvers.LSODA()
        self.tolerances = {}
        self.t_span = None
        self.save_at = None
        self.event_times = True

    @property
    def used_variables(self) -> list[Variable | Derivative]:
        """The variables integrated by the solver, in the order of the state."""
        return [variable_of(v) for v in self.compiled.variables]

    @property
    def used_parameters(self) -> list[Parameter]:
        """The parameters of the system that the simulation uses.

        Unlike ``compiled.parameters``, this leaves out the parameters generated by
        the compiler (modes of locked conditions, and selectors of parameters that
        events change), and lists a parameter that events change under its own
        name. Each can be set with :meth:`with_values`. Its value in a problem is
        ``problem.p[sim.parameter_index(parameter)]``.
        """
        holders = {holder: k for k, holder in self.compiled.aliases.items()}
        return [
            holders.get(k, k)
            for k in self.compiled.parameters
            if k in holders
            or not (k in self.compiled.hidden or k in self.compiled.algebraic)
        ]

    def parameter_index(self, parameter: Parameter) -> int:
        """Position of a used parameter in ``problem.p``."""
        holder = self.compiled.aliases.get(parameter, parameter)
        return list(self.compiled.parameters).index(holder)

    def with_values(
        self, values: Mapping[Components, Initial], /, *, append: bool = True
    ) -> Simulator:
        sim = copy.copy(self)
        sim.values = values if not append else self.values | values
        return sim

    def with_events(
        self,
        events: Mapping[str, Event] | Sequence[Event],
        /,
        *,
        append: bool = True,
        recompile: bool = False,
    ) -> Simulator:
        """Return a new simulator with these events, besides those of the system.

        ``events`` maps names to events, which refer to the components of the system:
        ``sim.with_events({"dose": Event(Model.t > 1, {Model.x: Model.x + 1})})``.
        Events in a sequence are named ``event_0``, ``event_1``, and so on. An event
        replaces the one added before with the same name. With ``append=False``, the
        new events replace all those added before. Those declared in the system
        always stay.

        The results are the same as with the events declared in the system, and the
        compiled equations are reused. Some events need other equations, and raise
        ValueError unless ``recompile=True``, which compiles them again if needed:

        - a parameter that follows an expression that is not constant
          (with ``frozen=True`` it keeps a number, and needs no compilation),
        - a change of a parameter that depends on time or variables,
        - an event that uses a variable that no equation uses.

        Model reports don't include the added events.
        """
        if isinstance(events, Event) or not isinstance(events, Mapping | Sequence):
            raise TypeError("events must be a mapping from names to Events or a list")

        added = dict(self._added_events) if append else {}
        declared = {str(e) for e in self._base_compiler.events}
        if not isinstance(events, Mapping):
            names = (
                name
                for i in itertools.count()
                if (name := f"event_{i}") not in added and name not in declared
            )
            events = dict(zip(names, list(events)))
        for name, event in events.items():
            if name in declared:
                raise ValueError(f"{name} is already an event of the system")
            added[name] = self._own_event(name, event)

        sim = copy.copy(self)
        sim._added_events = added
        sim._compiler, sim.compiled = self._compile_events(added, recompile)
        sim.transform = sim._compile_transform(*self._transform_args)
        return sim

    def _compile_events(
        self, added: Mapping[str, Event], recompile: bool
    ) -> tuple[SystemCompiler, Compiled]:
        """The compiled system with the added events, and the compiler of its equations.

        The equations can already include some of the added events.
        """

        def add_to(compiler: SystemCompiler):
            rest = [e for k, e in added.items() if k not in compiler.added_events]
            return compiler, add_events(compiler, rest)

        def compile_with(events: Mapping[str, Event]) -> SystemCompiler:
            base: SystemCompiler = self._base_compiler
            return SystemCompiler(
                base.system,
                base.backend,
                lock_conditions=base.lock_conditions,
                added_events=events,
            )

        compiler: SystemCompiler = self._compiler
        if any(added.get(k) is not e for k, e in compiler.added_events.items()):
            # Some event in the equations was removed or replaced.
            compiler = self._base_compiler
        try:
            return add_to(compiler)
        except RecompileNeeded as error:
            if not recompile:
                raise
            reasons = error.reasons

        # Leave the events that don't affect the equations out of them, so they can be
        # replaced without compiling again. Those left out change no parameters, and
        # only use variables in the state, so they can always be added.
        in_equations = {
            k: e
            for k, e in added.items()
            if k in reasons
            or k in compiler.added_events
            or any(isinstance(x, Parameter) for x in e.changes)
        }
        return add_to(compile_with(in_equations))

    def _own_event(self, name: str, event: Event) -> Event:
        """A copy of the event with this name, after checking its components."""
        if not isinstance(event, Event):
            raise TypeError(
                f"{name} must be a poincare.Event, got {type(event).__name__}. "
                "Events of scipy_events go in Simulator.solve(events=...)."
            )
        compiled = self._base_compiler.compiled
        time = compiled.independent[0]

        def in_system(x: Node) -> bool:
            if isinstance(x, Derivative):
                return x.variable in compiled.mapper
            if isinstance(x, Independent) and time.name == "":
                # The system has no Independent, so the event can bring its own.
                units = getattr(x.default, "dimensionality", None)
                return x.name == "" and units == self.model._independent_units
            return x == time or x in compiled.mapper

        for value in (event.trigger, *event.changes, *event.changes.values()):
            for x in yield_named(value):
                if isinstance(x, Node) and not in_system(x):
                    raise ValueError(f"{x}, used by {name}, is not in the system")

        own = copy.copy(event)
        own.name = name
        own.parent = None
        return own

    def with_solver(self, solver: solvers.Solver, /) -> Simulator:
        sim = copy.copy(self)
        sim.solver = solver
        return sim

    def with_tolerances(
        self,
        *,
        rtol: float | None = None,
        atol: float
        | pint.Quantity
        | Mapping[Variable | Derivative, float | pint.Quantity]
        | None = None,
    ) -> Simulator:
        """Return a new simulator with other tolerances, used instead of the solver's.

        ``atol`` is the absolute error allowed in the variables, not in the state that
        the solver integrates. It can be:

        - a number, used for every variable, in base units,
        - a quantity, used for the variables with compatible units. The others keep
          the ``atol`` of the solver,
        - a mapping from variables to their tolerances:
          ``atol={Model.x: 1 * u.nM, Model.n: 1 * u.fmol}``. The others keep the
          ``atol`` of the solver.

        If ``rtol`` or ``atol`` is not given, it keeps its value. A new ``atol``
        replaces the previous one, also if both are mappings.
        """
        if rtol is None and atol is None:
            raise TypeError("must provide rtol and/or atol.")
        if isinstance(atol, Mapping):
            variables = self.used_variables
            for k in atol:
                if not isinstance(k, Variable | Derivative):
                    raise TypeError(f"atol must have variables as keys, got {k!r}")
                if k not in variables:
                    raise ValueError(
                        f"{k} is not a variable that the solver integrates"
                    )
            atol = dict(atol)
        elif atol is not None and not isinstance(atol, Number | pint.Quantity):
            raise TypeError(
                "atol must be a number, a quantity or a mapping from variables to "
                f"their tolerances, got {atol!r}"
            )
        sim = copy.copy(self)
        given = {"rtol": rtol, "atol": atol}
        sim.tolerances = self.tolerances | {
            k: v for k, v in given.items() if v is not None
        }
        return sim

    def _solver_for(self, problem: Problem | None = None) -> solvers.Solver:
        """The solver with the tolerances of with_tolerances.

        Without a problem, it uses the one with the current values if it needs it.
        """
        if len(self.tolerances) == 0:
            return self.solver
        tolerances = dict(self.tolerances)
        if not isinstance(tolerances.get("atol", 0), Number):
            if problem is None:
                problem = self.create_problem()
            tolerances["atol"] = _atol_of_variables(
                tolerances["atol"],
                self.used_variables,
                problem,
                default=self.solver.atol,
            )
        return replace(self.solver, **tolerances)

    def with_times(
        self,
        *,
        t_span: tuple[float, float] | pint.Quantity | None = None,
        save_at: ArrayLike | None = None,
        event_times: bool | None = None,
    ) -> Simulator:
        """Return a new simulator that integrates over ``t_span`` and saves at ``save_at``.

        ``event_times`` sets whether the output has rows at the times of events
        (see :meth:`solve`). Given alone, it keeps the stored times.
        """
        if t_span is None and save_at is None and event_times is None:
            raise TypeError("must provide t_span and/or save_at, or event_times.")
        sim = copy.copy(self)
        if t_span is not None or save_at is not None:
            sim.t_span = t_span
            sim.save_at = save_at
        if event_times is not None:
            sim.event_times = event_times
        return sim

    def with_transform(
        self,
        transform: Sequence[Value] | Mapping[Hashable, Value] | None = None,
        /,
        *,
        append: bool = False,
    ) -> Simulator:
        sim = copy.copy(self)
        sim._transform_args = (transform, append)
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
            transform = transform | {str(v): v for v in self.used_variables}
        return compile_transform(self.model, self.compiled, transform)

    def _eval(self, content: Mapping[Any, Any]) -> dict[Any, Any]:
        """Evaluate initial values, parameters and outputs to numbers or quantities."""
        libsl = self.compiled.libsl
        assert libsl is not None

        def piecewise(*args):
            if any(isinstance(x, pint.Quantity) for x in args):
                return select_quantity(*args)
            return libsl.real.piecewise(*args)

        # The piecewise of the backends does not accept quantities.
        symbolic_piecewise = UserFunction("piecewise", output_type=Real)
        symbolic_piecewise.register_impl(piecewise, "default")

        def prepare(value: Any) -> Any:
            info = piecewise_info(value)
            if info is not None:
                return symbolic_piecewise(*info.args)
            return _exact_to_float(value)

        return eval_content(
            {k: traversal.transform(v, prepare) for k, v in content.items()},
            libsl,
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

        # The tolerances of the states need the factors.
        factors = {("factor", v): state_factor(v) for v in self.compiled.definitions}
        content = ChainMap(
            values,
            self.compiled.mapper,
            compiled_transform.output,
            factors,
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
                    *factors,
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
        state_factors = None
        if len(factors) > 0:
            state_factors = np.array(
                [
                    float(rescale(result.get(("factor", v), 1)))
                    for v in self.used_variables
                ]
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
            event_roots=self.compiled.event_roots,
            values=[result[k] for k in self.used_variables],
            states=[result[k] for k in self.compiled.variables],
            factors=state_factors,
            event_changes={
                str(e): e.changes
                for e in (*self._compiler.events, *self._added_events.values())
            },
        )

    def solve(
        self,
        *,
        t_span: tuple[float, float] | None = None,
        save_at: ArrayLike | None = None,  # TODO: maybe allow to be positional?
        events: Sequence[Events] = (),
        check_dimensionality: bool = True,
        event_times: bool | None = None,
    ):
        """Integrate the system and return an ``xr.Dataset`` indexed by ``time``.

        ``t_span``, ``save_at`` and ``event_times`` each fall back to the value set
        with :meth:`with_times` when not given.

        With ``event_times`` (the default), at each change made by an event of the
        system the output has a row with the values just before it and one with the
        values after it, and a terminal event adds a row where it stopped.
        ``event_times=False`` leaves these rows out. Either way,
        ``ds.attrs["events"]`` has the times each event fired.
        """
        if event_times is None:
            event_times = self.event_times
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
        undefined = [str(v) for v, d in zip(self.used_variables, dy) if np.isnan(d)]
        if len(undefined) > 0:
            raise ValueError(
                f"The equations of {', '.join(undefined)} are undefined (NaN) "
                "at the initial values."
            )
        solution = self._solver_for(problem)(problem, save_at=save_at, events=events)
        if not event_times and getattr(solution, "event_rows", None) is not None:
            keep = ~solution.event_rows
            solution = replace(solution, t=solution.t[keep], y=solution.y[keep])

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
        if any(not e.internal for e in self.compiled.events):
            ds.attrs["events"] = {
                name: t * timescale for name, t in solution.event_times.items()
            }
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
