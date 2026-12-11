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
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from symbolite import real
from symbolite.abstract import Boolean
from symbolite.core.call import Call
from symbolite.core.symbolite_object import get_symbolite_info
from symbolite.ops import traversal, yield_named

from .types import (
    Derivative,
    Event,
    Independent,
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


def _piecewise_info(value: Any):
    if not isinstance(value, real.Real):
        return None
    inner = get_symbolite_info(value).value
    if not isinstance(inner, Call):
        return None
    info = get_symbolite_info(inner)
    if info.func is not real.piecewise:
        return None
    return info


# The sign of g = a - b on the side where the comparison has its value at a == b:
# a > b is false at a == b, like a < b, so a > b reports a negative g there.
_ZERO_SIDE = {"gt": -1.0, "lt": 1.0, "ge": 1.0, "le": -1.0}


def _is_comparison(value: Any) -> bool:
    if not isinstance(value, Boolean):
        return False
    inner = get_symbolite_info(value).value
    if not isinstance(inner, Call):
        return False
    func = get_symbolite_info(get_symbolite_info(inner).func)
    return func.namespace == "real" and func.name in _COMPARISONS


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

    def mode_for(comparison: Boolean) -> real.Real:
        try:
            mode = modes[comparison]
        except KeyError:
            i = len(modes)
            mode = modes[comparison] = hidden_parameter(None, f"_mode_{i}", 0)
            locking.modes.append((mode, comparison))
            call = get_symbolite_info(get_symbolite_info(comparison).value)
            a, b = call.args
            locking.events.append(
                LoweredEvent(
                    name=f"_mode_{i}",
                    g=a - b,
                    direction=0.0,
                    terminal=False,
                    assignments={},
                    internal=True,
                    zero_side=_ZERO_SIDE.get(get_symbolite_info(call.func).name, 0.0),
                )
            )
        return mode > 0.5

    def lock_leaf(node: Any) -> Any:
        if _is_comparison(node) and _depends_on_time_or_state(node):
            return mode_for(node)
        return traversal.KEEP

    def rule(node: Any) -> Any:
        info = _piecewise_info(node)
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
