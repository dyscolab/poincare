"""Lowering of events and piecewise expressions for numerical simulation.

Only the numerical compile uses this module. The System, SymPy and the model
report keep the events and piecewise expressions as written.

Parameters changed by events
----------------------------
A parameter that an event changes is lowered in one of two ways:

- If every change to it is frozen and its default is constant between events,
  it stays a plain entry of the parameter vector, and its events write it.
- Otherwise its default becomes a piecewise expression over a hidden selector
  parameter ``_sel_<name>``. Branch 0 is the default, held by a hidden parameter
  ``_<name>_0`` when the default is constant, so that ``with_values`` can still
  change it. Each following change adds a branch with its expression, and each
  frozen change a branch that reads a hidden parameter ``_<name>_<k>``, which the
  event writes. The event sets the selector.

Parameters that depend on anything an event changes are algebraic, and are
substituted into the equations, as parameters that depend on time or variables.

Locked conditions
-----------------
After substitution, every comparison inside a piecewise of the right-hand side
that depends on time or the state is replaced by a hidden mode parameter
``_mode_<i>``, set to 1 when the comparison is true. An internal event on
g = a - b updates the modes when the comparison changes, so the right-hand side
is smooth between events. Modes are also recomputed at the initial time and
after every change, since a reset can move the state across a threshold
without a crossing.

Shared thresholds
-----------------
``a < b``, ``a >= b`` and ``a <= b`` are written with ``b > a``, ``~(b > a)`` and
``~(a > b)``, so a comparison and its negation share a mode. Events whose g is the
same up to sign are compiled to one function (see :func:`merge_crossings`), which
scipy_events evaluates and solves once for all of them.

Fixed times
-----------
When every event depends only on time and on parameters that stay constant, the
times where it can cross are known before integrating: each g is made of
expressions linear in time, joined by minimum and maximum, and it can only change
sign where one of them is zero (see :func:`time_crossings`). LSODA then integrates
from one event to the next with odeint, without looking for crossings.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from symbolite import real
from symbolite.abstract import Boolean
from symbolite.core.call import Call
from symbolite.core.symbolite_object import get_symbolite_info
from symbolite.ops import as_code, traversal, yield_named

from .types import (
    Derivative,
    Event,
    Independent,
    Number,
    Parameter,
    System,
    Variable,
)

_COMPARISONS = {"lt", "le", "gt", "ge", "eq", "ne"}


@dataclass(frozen=True)
class LoweredEvent:
    """An event whose changes only write state entries and plain parameters."""

    name: str
    g: Any
    direction: float
    terminal: bool
    assignments: dict[Any, Any]
    internal: bool = False
    "Generated to lock a condition. Its changes are made by the mode update."
    changes_state: bool = False
    "Whether a user event changes something, so the output shows the jump."
    zero_side: float = 0.0
    """For a mode, the sign reported when g is exactly 0: the side where the
    comparison has its value at g = 0. A g that stays at 0 is then not a crossing."""


@dataclass
class EventLowering:
    events: list[LoweredEvent] = field(default_factory=list)
    defaults: dict[Parameter, Any] = field(default_factory=dict)
    "Parameters whose default is replaced by a piecewise over a selector."
    hidden: list[Parameter] = field(default_factory=list)
    aliases: dict[Parameter, Parameter] = field(default_factory=dict)
    "with_values on the key changes the value."
    changed: set[Parameter] = field(default_factory=set)
    "Parameters that events change: their dependents are algebraic."
    followed: dict[Parameter, list[tuple[Event, Any]]] = field(default_factory=dict)
    "Expressions that parameters follow after an event."


def hidden_parameter(owner: Parameter | None, name: str, default: Any) -> Parameter:
    p = Parameter(default=default)
    object.__setattr__(p, "name", name)
    object.__setattr__(p, "parent", None if owner is None else owner.parent)
    return p


def make_is_dynamic(defaults: Mapping[Parameter, Any], changed: set[Parameter]):
    """Whether a value depends on time, a variable or a changed parameter."""
    cache: dict[Parameter, bool] = {}

    def default_of(p: Parameter):
        return defaults.get(p, p.default)

    def is_dynamic(value: Any) -> bool:
        if not isinstance(value, real.Real | Boolean):
            return False
        for named in yield_named(value):
            if isinstance(named, Independent | Variable | Derivative):
                return True
            if isinstance(named, Parameter):
                if named in changed:
                    return True
                if named not in cache:
                    cache[named] = False  # guards against cycles
                    cache[named] = is_dynamic(default_of(named))
                if cache[named]:
                    return True
        return False

    return is_dynamic


def lower_events(
    system: System | type[System], events: Iterable[Event] | None = None
) -> EventLowering:
    """Lower the events of the system, or the given ones if already collected."""
    if events is None:
        events = system._yield(Event)
    events = sorted(events, key=str)
    lowering = EventLowering()
    if len(events) == 0:
        return lowering

    for event in events:
        event._check_targets()

    assignments: dict[str, dict[Any, Any]] = {str(e): {} for e in events}
    parameter_changes: dict[Parameter, list[tuple[Event, Any]]] = {}
    for event in events:
        for target, value in event.changes.items():
            if isinstance(target, Parameter):
                parameter_changes.setdefault(target, []).append((event, value))
            else:
                assignments[str(event)][target] = value

    is_dynamic = make_is_dynamic({}, set(parameter_changes))

    def frozen(event: Event, value: Any) -> bool:
        # Following a value that is constant between events is the same as
        # keeping it, so it needs no selector.
        return event.frozen or not is_dynamic(value)

    for parameter, changes in parameter_changes.items():
        constant_default = not is_dynamic(parameter.default)
        if constant_default and all(frozen(e, v) for e, v in changes):
            lowering.changed.add(parameter)
            for event, value in changes:
                assignments[str(event)][parameter] = value
            continue

        selector = hidden_parameter(parameter, f"_sel_{parameter.name}", 0)
        lowering.hidden.append(selector)
        lowering.changed.add(selector)
        if constant_default:
            branch_0 = hidden_parameter(
                parameter, f"_{parameter.name}_0", parameter.default
            )
            lowering.hidden.append(branch_0)
            lowering.aliases[parameter] = branch_0
        else:
            branch_0 = parameter.default

        pieces = []
        for k, (event, value) in enumerate(changes, start=1):
            if event.frozen:
                holder = hidden_parameter(parameter, f"_{parameter.name}_{k}", 0)
                lowering.hidden.append(holder)
                lowering.changed.add(holder)
                assignments[str(event)][holder] = value
                pieces.append((holder, selector.eq(k)))
            else:
                lowering.followed.setdefault(parameter, []).append((event, value))
                pieces.append((value, selector.eq(k)))
            assignments[str(event)][selector] = k
        lowering.defaults[parameter] = real.piecewise(*pieces, branch_0)

    for event in events:
        lowering.events.append(
            LoweredEvent(
                name=str(event),
                g=event.g,
                direction=event.direction,
                terminal=event.terminal,
                assignments=assignments[str(event)],
                changes_state=len(event.changes) > 0,
            )
        )
    return lowering


def piecewise_info(value: Any):
    if not isinstance(value, real.Real):
        return None
    inner = get_symbolite_info(value).value
    if not isinstance(inner, Call):
        return None
    info = get_symbolite_info(inner)
    if info.func is not real.piecewise:
        return None
    return info


def _call_parts(value: Any) -> tuple[str, str, tuple[Any, ...]] | None:
    """Namespace, name and arguments of a symbolic call, or None."""
    if not isinstance(value, real.Real | Boolean):
        return None
    inner = get_symbolite_info(value).value
    if not isinstance(inner, Call):
        return None
    info = get_symbolite_info(inner)
    func = get_symbolite_info(info.func)
    return func.namespace, func.name, info.args


def _crossing_key(g: Any) -> tuple[tuple[str, str], float]:
    """A key that is the same for g and -g, and the sign that tells them apart."""

    def code(x: Any) -> str:
        # as_code is iterative, while hashing deep expressions is recursive.
        return repr(float(x)) if isinstance(x, Number) else as_code(x)

    sign = 1.0
    while (parts := _call_parts(g)) is not None and parts[:2] == ("real", "neg"):
        (g,) = parts[2]
        sign = -sign
    match parts:
        case ("real", "sub", (a, b)):
            key = code(a), code(b)
        case _:
            key = code(g), code(0)
    if key[0] > key[1]:
        return (key[1], key[0]), -sign
    return key, sign


def merge_crossings(events: Iterable[LoweredEvent]) -> list[LoweredEvent]:
    """Give events with the same g, up to sign, the same g object.

    The direction and zero_side of the events whose g changes sign are flipped.
    """
    first: dict[tuple[str, str], tuple[Any, float]] = {}
    out = []
    for event in events:
        key, sign = _crossing_key(event.g)
        g, first_sign = first.setdefault(key, (event.g, sign))
        flip = sign * first_sign
        out.append(
            replace(
                event,
                g=g,
                direction=flip * event.direction,
                zero_side=flip * event.zero_side,
            )
        )
    return out


def _linear_in_time(value: Any, is_time) -> tuple[Any, Any] | None:
    """Slope and intercept of an expression that is linear in time, or None."""

    def is_number(x: Any, n: float) -> bool:
        return isinstance(x, Number) and x == n

    def add(a, b):
        if is_number(a, 0):
            return b
        return a if is_number(b, 0) else a + b

    def mul(a, b):
        if is_number(a, 0) or is_number(b, 0):
            return 0
        if is_number(a, 1):
            return b
        return a if is_number(b, 1) else a * b

    def linear(x: Any) -> tuple[Any, Any] | None:
        if not isinstance(x, real.Real) or not any(map(is_time, yield_named(x))):
            return 0, x
        if is_time(x):
            return 1, 0
        match _call_parts(x):
            case ("real", "pos", (a,)):
                return linear(a)
            case ("real", "neg", (a,)):
                args = [linear(a)]
            case ("real", "add" | "sub" | "mul" | "truediv", (a, b)):
                args = [linear(a), linear(b)]
            case _:
                return None
        if None in args:
            return None
        match _call_parts(x)[1], args:
            case "neg", [(a1, a0)]:
                return mul(-1, a1), mul(-1, a0)
            case "add", [(a1, a0), (b1, b0)]:
                return add(a1, b1), add(a0, b0)
            case "sub", [(a1, a0), (b1, b0)]:
                return add(a1, mul(-1, b1)), add(a0, mul(-1, b0))
            case "mul", [(a1, a0), (b1, b0)] if is_number(a1, 0) or is_number(b1, 0):
                return add(mul(a1, b0), mul(a0, b1)), mul(a0, b0)
            case "truediv", [(a1, a0), (b1, b0)] if is_number(b1, 0):
                return a1 if is_number(a1, 0) else a1 / b0, a0 / b0
        return None

    return linear(value)


def time_crossings(
    g: Any, changed: Iterable[Parameter]
) -> list[tuple[Any, Any]] | None:
    """Slopes and intercepts of the parts of g, if its crossings have fixed times.

    g can only change sign at the zeros of these parts. Returns None if g depends
    on the state or on parameters that events change, or if it is not made of
    expressions linear in time joined by minimum and maximum.
    """
    changed = set(changed)
    if isinstance(g, real.Real) and any(
        isinstance(x, Variable | Derivative) or x in changed for x in yield_named(g)
    ):
        return None

    parts = []
    stack = [g]
    while stack:
        x = stack.pop()
        match _call_parts(x):
            case ("real", "min" | "max", args):
                stack.extend(args)
                continue
            case ("real", "neg", (a,)):
                stack.append(a)
                continue
        part = _linear_in_time(x, lambda n: isinstance(n, Independent))
        if part is None:
            return None
        parts.append(part)
    return parts


def _is_comparison(value: Any) -> bool:
    if not isinstance(value, Boolean):
        return False
    parts = _call_parts(value)
    return parts is not None and parts[0] == "real" and parts[1] in _COMPARISONS


def _depends_on_time_or_state(value: Any) -> bool:
    return any(
        isinstance(x, Independent | Variable | Derivative) for x in yield_named(value)
    )


@dataclass
class Locking:
    modes: list[tuple[Parameter, Boolean]] = field(default_factory=list)
    "Each mode and the comparison it locks."
    events: list[LoweredEvent] = field(default_factory=list)


def lock_conditions(expressions: Iterable[Any]) -> tuple[list[Any], Locking]:
    """Replace comparisons on time or state inside piecewise by mode parameters."""
    locking = Locking()
    modes: dict[Boolean, Parameter] = {}

    def mode_for(comparison: Boolean) -> Boolean:
        _, name, (a, b) = _call_parts(comparison)
        match name:
            case "gt" | "eq":
                return locked(comparison, name, a, b) > 0.5
            case "le":
                return locked(real.gt(a, b), "gt", a, b) <= 0.5
            case "lt":
                return locked(real.gt(b, a), "gt", b, a) > 0.5
            case "ge":
                return locked(real.gt(b, a), "gt", b, a) <= 0.5
            case "ne":
                return locked(real.eq(a, b), "eq", a, b) <= 0.5
        raise ValueError(f"unknown comparison {name}")

    def locked(comparison: Boolean, name: str, a: Any, b: Any) -> Parameter:
        try:
            mode = modes[comparison]
        except KeyError:
            i = len(modes)
            mode = modes[comparison] = hidden_parameter(None, f"_mode_{i}", 0)
            locking.modes.append((mode, comparison))
            locking.events.append(
                LoweredEvent(
                    name=f"_mode_{i}",
                    g=a - b,
                    direction=0.0,
                    terminal=False,
                    assignments={},
                    internal=True,
                    # a > b is false at a == b, like on the side where g < 0.
                    zero_side=-1.0 if name == "gt" else 0.0,
                )
            )
        return mode

    def lock_leaf(node: Any) -> Any:
        if _is_comparison(node) and _depends_on_time_or_state(node):
            return mode_for(node)
        return traversal.KEEP

    def rule(node: Any) -> Any:
        info = piecewise_info(node)
        if info is None:
            return traversal.KEEP
        args = list(info.args)
        changed = False
        for i in range(1, len(args) - 1, 2):
            new = traversal.transform(args[i], lock_leaf)
            if new is not args[i]:
                args[i] = new
                changed = True
        if not changed:
            return traversal.KEEP
        return real.piecewise.from_call_args(*args)

    out = [traversal.transform(e, rule) for e in expressions]
    return out, locking
