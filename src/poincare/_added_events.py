"""Events added to a compiled system, without compiling its equations again.

The compiled right-hand side reads the state and the parameters from the vectors y
and p. An event only needs to write them, so it can be added while the equations
stay the same:

- The components that the event uses are replaced by their positions in y and p.
  Parameters that are not in p yet are added at the end.
- Parameters in p that depend on others that the new events change, such as
  ``k2 = 2 * k``, are calculated again after all simultaneous changes, in the
  function that also updates the modes of locked conditions.

Other events change the equations, and :func:`add_events` raises
:class:`RecompileNeeded` for them: those that make a parameter follow an expression,
that change a parameter that was substituted into the equations, or that use a
variable that is not in the state.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import symbolite.abstract as libabstract
from symbolite import real, vector
from symbolite.abstract import Boolean
from symbolite.abstract.lang import Assign, Block
from symbolite.ops import substitute, translate, yield_named

from ._events import LoweredEvent, make_is_dynamic, merge_crossings
from ._node import Node
from .compile import (
    Compiled,
    State,
    SystemCompiler,
    _build_event_roots,
    _compile_event,
    _compile_event_roots,
    _compile_g,
    build_change_block,
    build_g_block,
    change_states,
    vector_mapping,
)
from .types import (
    Constant,
    Derivative,
    Event,
    Independent,
    Parameter,
    Variable,
    _show,
)
from .units import strip_quantities


class RecompileNeeded(ValueError):
    """Some events cannot be added without compiling the equations again."""

    def __init__(self, reasons: Mapping[str, str]):
        self.reasons = dict(reasons)
        lines = [f"- {name}: {reason}" for name, reason in self.reasons.items()]
        super().__init__(
            "These events change the compiled equations:\n"
            + "\n".join(lines)
            + "\nUse with_events(..., recompile=True) to compile the equations again."
        )


class _NotInState(Exception):
    pass


def _find_reasons(
    compiler: SystemCompiler, events: Iterable[Event], is_dynamic: Callable[[Any], bool]
) -> dict[str, str]:
    """Why the parameter changes of each event need other equations, if they do."""
    lowering = compiler.lowering
    reasons: dict[str, str] = {}
    changing = []
    for event in events:
        for target, value in event.changes.items():
            if not isinstance(target, Parameter):
                continue
            changing.append(str(event))
            if target in lowering.defaults:
                reason = f"{target} follows an expression in the compiled equations"
            elif is_dynamic(target.default):
                reason = (
                    f"{target} depends on time, variables or parameters "
                    "that events change"
                )
            elif not event.frozen and is_dynamic(value):
                reason = (
                    f"{target} would follow {_show(value)}, which is not constant "
                    "(with frozen=True it would keep the value at the event)"
                )
            else:
                continue
            reasons.setdefault(str(event), reason)

    # A parameter that the compiled events set to a constant may have to follow
    # an expression, if the constant depends on what the new events change.
    for event in compiler.events:
        for target, value in event.changes.items():
            if not isinstance(target, Parameter):
                continue
            if target in lowering.defaults:
                affected = target in lowering.aliases and is_dynamic(target.default)
            else:
                affected = is_dynamic(target.default) or (
                    not event.frozen and is_dynamic(value)
                )
            if affected:
                for name in changing:
                    reasons.setdefault(
                        name, f"{target}, which {event.name} changes, depends on it"
                    )
    return reasons


def add_events(compiler: SystemCompiler, events: Iterable[Event]) -> Compiled:
    """The compiled system with more events, and the same compiled equations.

    Raises RecompileNeeded if the events change the equations. The results are the
    same as with the events declared in the system.
    """
    events = list(events)
    compiled = compiler.compiled
    if len(events) == 0:
        return compiled
    for event in events:
        event._check_targets()

    symbolic = compiler.symbolic
    defaults = compiler.lowering.defaults
    changed = symbolic.changed | {
        target for e in events for target in e.changes if isinstance(target, Parameter)
    }
    is_dynamic = make_is_dynamic(defaults, changed)
    reasons = _find_reasons(compiler, events, is_dynamic)

    time = _find_time(symbolic.independent[0], events)
    variables = set(symbolic.variables)
    states = {v.variable: v for v in variables if isinstance(v, State)}
    equations = compiler.no_algebraics.func
    # Dicts keep the order: the positions of the compiled parameters don't change.
    parameters = dict.fromkeys(symbolic.parameters)
    mapper = dict(symbolic.mapper)

    def resolve(node: Node, *, expand: bool = False) -> Any:
        """The component as an expression of the state and the parameters in p.

        With ``expand``, parameters in p that depend on changed ones are expressions.
        """
        match node:
            case Independent():
                return time
            case Variable() | Derivative():
                if node in variables:
                    return node
                if node in symbolic.definitions:
                    return symbolic.definitions[node]
                if node in equations:
                    return equations[node]
                raise _NotInState(str(node))
            case Constant():
                parameter = Parameter(default=node.default)
                parameter.__set_name__(node.parent, node.name)
                parameters.setdefault(parameter)
                mapper[parameter] = node
                return parameter
            case Parameter():
                if node in changed and node not in defaults:
                    parameters.setdefault(node)
                    return node
                if node in parameters and not expand:
                    return node
                default = defaults.get(node, node.default)
                if is_dynamic(default):
                    return resolve_all(default, expand=expand)
                parameters.setdefault(node)
                return node
        return node

    def resolve_all(value: Any, *, expand: bool = False) -> Any:
        if not isinstance(value, real.Real | Boolean):
            return value
        nodes = {x for x in yield_named(value) if isinstance(x, Node)}
        value = substitute(value, {x: resolve(x, expand=expand) for x in nodes})
        # Expands user functions, as eval_content does for the equations.
        return translate(value, libabstract)

    lowered = []
    for event in events:
        try:
            lowered.append(
                LoweredEvent(
                    name=str(event),
                    g=resolve_all(event.g),
                    direction=event.direction,
                    terminal=event.terminal,
                    assignments={
                        resolve(target): resolve_all(value)
                        for target, value in change_states(
                            event.changes, states
                        ).items()
                    }
                    if str(event) not in reasons
                    else {},
                    changes_state=len(event.changes) > 0,
                )
            )
        except _NotInState as error:
            reasons.setdefault(
                str(event), f"{error} is not in the state, since no equation uses it"
            )
    if len(reasons) > 0:
        raise RecompileNeeded(reasons)

    derived = {
        p: resolve_all(p.default, expand=True)
        for p in symbolic.parameters
        if p not in changed and p not in symbolic.hidden and is_dynamic(p.default)
    }

    symbolic = replace(
        symbolic,
        independent=(time,),
        parameters=list(parameters),
        mapper=mapper,
        events=[*symbolic.events, *lowered],
        algebraic=symbolic.algebraic | derived.keys(),
        changed=changed | derived.keys(),
    )
    return _compile_events(compiler, symbolic, derived)


def _find_time(compiled: Independent, events: Iterable[Event]) -> Independent:
    """The Independent of the system, or that of the events if the system has none."""
    if compiled.name != "":
        return compiled
    used = {
        x
        for event in events
        for value in (event.g, *event.changes.values())
        if isinstance(value, real.Real)
        for x in yield_named(value)
        if isinstance(x, Independent)
    }
    if len(used) > 1:
        raise TypeError(f"more than one independent variable found: {used}")
    return used.pop() if used else compiled


def _compile_events(
    compiler: SystemCompiler, symbolic: Compiled, derived: Mapping[Parameter, Any]
) -> Compiled:
    """Compile the events of ``symbolic`` that ``compiler`` doesn't have yet."""
    compiled = compiler.compiled
    libsl = compiled.libsl
    assert libsl is not None
    variables, parameters = list(symbolic.variables), list(symbolic.parameters)
    mapping = vector_mapping(symbolic.independent[0], variables, parameters)
    mapping[compiled.independent[0]] = mapping["t"]

    def vectorize(expr):
        return substitute(strip_quantities(expr), mapping)

    # The first event with each g keeps it, so those already compiled don't change.
    merged = merge_crossings(
        replace(event, g=vectorize(event.g)) for event in symbolic.events
    )
    n_compiled = len(compiled.events)
    g_funcs = {id(m.g): e.g for m, e in zip(merged[:n_compiled], compiled.events)}
    events = list(compiled.events)
    for event in merged[n_compiled:]:
        g = g_funcs.get(id(event.g))
        if g is None:
            g = g_funcs[id(event.g)] = _compile_g(
                build_g_block(event.g, mapping), libsl
            )
        block = build_change_block(
            event.assignments, vectorize, mapping, variables, parameters
        )
        events.append(_compile_event(replace(event, assignments=block), g, libsl))

    mode_init = compiled.mode_init
    if len(derived) > 0:
        p, p_new = mapping["p"], vector.Vector("p_new")
        block = Block(
            inputs=(p, p_new),
            lines=tuple(
                Assign(p_new[parameters.index(k)], vectorize(value))
                for k, value in derived.items()
            ),
            outputs=(p_new,),
        )
        mode_init = _update_derived_first(translate(block, libsl=libsl), mode_init)

    event_roots = None
    if (roots := _build_event_roots(symbolic, vectorize, mapping["p"])) is not None:
        block, sizes = roots
        event_roots = _compile_event_roots(translate(block, libsl=libsl), sizes)

    return replace(
        compiled,
        independent=symbolic.independent,
        parameters=parameters,
        mapper=symbolic.mapper,
        events=events,
        mode_init=mode_init,
        event_roots=event_roots,
        algebraic=symbolic.algebraic,
        changed=symbolic.changed,
    )


def _update_derived_first(func, mode_init):
    """Calculate the derived parameters, and then the modes, which can use them."""

    def update(t, y, p):
        p = np.asarray(func(p, np.array(p)), dtype=float)
        return p if mode_init is None else mode_init(t, y, p)

    return update
