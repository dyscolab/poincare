from __future__ import annotations

import inspect
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import singledispatch
from numbers import Number
from types import ModuleType
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    Self,
    TypeVar,
    dataclass_transform,
    overload,
)
from typing import get_type_hints as get_annotations

import numpy as np
import pint
import xarray as xr
from symbolite import Real, real
from symbolite import abstract as libabstract
from symbolite.abstract import Boolean
from symbolite.core import Value
from symbolite.core.call import Call
from symbolite.core.symbolite_object import get_symbolite_info
from symbolite.ops import as_code, substitute, translate, yield_named

from . import units
from ._node import Node, NodeMapper

if TYPE_CHECKING:
    from .printing.table import Table

T = TypeVar("T")


units.register_with_pint(Real)


@units.register_with_pint
class Constant(Node, Real):
    def __init__(self, *, default: Initial | None):
        super().__init__()
        self.default = default
        units.check_units(self, default)

    def _copy_from(self, parent: Node):
        return self.__class__(default=substitute(self.default, NodeMapper(parent)))

    def __eq__(self, other: object):
        if other.__class__ is not self.__class__:
            return NotImplemented

        return self.default == other.default and super().__eq__(other)

    def __hash__(self) -> int:
        return super().__hash__()

    def __set__(self, obj, value: Initial | Constant):
        if isinstance(value, Constant):
            super().__set__(obj, value)
        elif isinstance(value, Initial):
            # Get or create instance with getattr
            constant: Constant = getattr(obj, self.name)
            units.check_units(constant, value)
            constant.default = value
        else:
            raise TypeError(f"unexpected type {type(value)} for {self.name}")


Initial = Number | Constant | pint.Quantity
Array1d = np.ndarray[tuple[int], np.dtype[np.floating]]


def _assign_equation_order(
    *,
    variable: Variable,
    order: int,
):
    if variable.equation_order is not None and variable.equation_order != order:
        raise ValueError(
            f"already assigned an equation to order {variable.equation_order}"
        )

    for der_order, der in variable.derivatives.items():
        if der_order >= order and der.initial is not None:
            raise ValueError(
                f"already assigned an initial to a higher order {der.order}"
            )

    variable.equation_order = order


@units.register_with_pint
class Parameter(Node, Real):
    equation_order: int = 0

    def __init__(self, *, default: Initial | Value | None):
        super().__init__()
        self.default = default
        units.check_units(self, default)

    def _copy_from(self, parent: Node):
        return self.__class__(default=substitute(self.default, NodeMapper(parent)))

    def __set__(self, obj, value: Initial | Value):
        if isinstance(value, Parameter):
            super().__set__(obj, value)
        elif isinstance(value, Initial | Value):
            # Get or create instance with getattr
            # Update initial value
            variable: Self = getattr(obj, self.name)
            units.check_units(variable, value)
            variable.default = value
        else:
            raise TypeError(f"unexpected type {type(value)} for {self.name}")

    def __hash__(self) -> int:
        return super().__hash__()

    def __eq__(self, other: object):
        if other.__class__ is not self.__class__:
            return NotImplemented

        return self.default == other.default and super().__eq__(other)


@translate.register
def translate_constant_parameter(obj: Constant | Parameter, libsl: ModuleType) -> Any:
    if libsl is libabstract:
        return obj
    elif obj.default is None:
        raise units.EvalUnitError
    else:
        return translate(obj.default, libsl)


@units.strip_node.register
def strip_constant_parameter(
    node: Constant | Parameter, stripper: units.UnitStripper
) -> Constant | Parameter:
    return node.__class__(default=stripper.substitute(node.default))


@units.register_with_pint
class Variable(Node, Real):
    initial: Initial | None
    derivatives: dict[int, Derivative]
    equation_order: int | None = None

    def __init__(self, *, initial: Initial | None):
        super().__init__()
        self.initial = initial
        self.derivatives = {}
        units.check_units(self, initial)

    def __getnewargs__(self):
        return (self.initial, self.derivatives, self.equation_order)

    def derive(self, *, initial: Initial | None = None) -> Derivative:
        return Derivative(self, initial=initial, order=1)

    def _copy_from(self, parent: Node):
        mapper = NodeMapper(parent)
        copy = self.__class__(initial=substitute(self.initial, mapper))
        for order, der in self.derivatives.items():
            copy.derivatives[order] = Derivative(
                copy, initial=substitute(der.initial, mapper), order=order
            )
        copy.equation_order = self.equation_order
        return copy

    def __set__(self, obj, value: Variable | Initial):
        if not isinstance(value, Initial | Variable):
            raise TypeError("unexpected type")

        try:
            variable = obj.__dict__[self.name]
        except KeyError:
            # Variable not yet created
            if isinstance(value, Variable):
                # Replace descriptor by adding it to obj.__dict__
                # Update derivatives initials
                super().__set__(obj, value)
                if (order := self.equation_order) is not None:
                    _assign_equation_order(variable=value, order=order)
                for order, self_der in self.derivatives.items():
                    if self_der.name == "":
                        continue  # derivative taken but not assigned
                    try:
                        value_der = value.derivatives[order]
                    except KeyError:
                        raise TypeError(
                            "must explicitly define higher order derivatives in the external Variable"
                        )
                    else:
                        obj.__dict__[self_der.name] = value_der
            elif isinstance(value, Initial):
                # Create internal variable and update its initial
                variable: Variable = getattr(obj, self.name)
                units.check_units(variable, value)
                variable.initial = value
        else:
            # Variable already assigned (by a Derivative)
            if isinstance(value, Variable):
                if value is not variable:
                    raise TypeError("wrongly assigned variable or derivative")
            elif isinstance(value, Initial):
                if variable.parent is not obj:
                    raise TypeError("cannot assign initial to an external variable")
                variable.initial = value

    def __hash__(self) -> int:
        return super().__hash__()

    def __eq__(self, other: object):
        if other.__class__ is not self.__class__:
            return NotImplemented

        return self.initial == other.initial and super().__eq__(other)


@singledispatch
def state_factor(variable: Variable) -> Real | Number:
    """Factor between a variable and the state that the solver integrates.

    The state is ``variable * state_factor(variable)``. An equation
    ``variable.derive() << f`` changes the state at the rate ``f * factor``, so if the
    factor changes, the state is what stays constant without equations. The rest of
    the system, the inputs and the outputs always use the variable.

    Other libraries register it for their own types of variables. The factor can be
    any expression, and factors other than 1 need variables of first order.
    """
    return 1


@units.register_with_pint
class Derivative(Node, Real):
    def __new__(
        cls,
        variable: Variable,
        *,
        initial: Initial | None = None,
        order: int,
    ):
        try:
            der = variable.derivatives[order]
        except KeyError:
            return super().__new__(cls)

        if initial is None:
            return der
        else:
            raise ValueError(
                f"already assigned an initial value to order {order} of variable {variable}"
            )

    def __init__(
        self,
        variable: Variable,
        *,
        initial: Initial | None = None,
        order: int,
    ):
        super().__init__()
        if self.name != "":
            # Existing derivative
            return
        self.variable = variable
        self.order = order
        self.initial = initial
        self._independent_units = units.derivative_implicit_dimensionality(
            self, initial
        )

    def __set_name__(self, cls: Node, name: str):
        super().__set_name__(cls, name)
        self.variable.derivatives[self.order] = self

    def __getnewargs_ex__(self):
        args = (self.variable,)
        kwargs = {
            "initial": self.initial,
            "order": self.order,
        }
        return args, kwargs

    def _copy_from(self, parent: Node) -> Self:
        variable: Variable = getattr(parent, self.variable.name)
        return variable.derivatives[self.order]

    def __set__(self, obj, value: Initial | Derivative):
        if not isinstance(value, Initial | Derivative):
            raise TypeError("unexpected type")

        # 3 cases to check:
        # - 1. variable and derivative are internal (assigned an Initial or using default)
        # - 2. variable and derivative are external (assigned Variable and Derivative)
        # - 3. variable and internal are mixed internal/external -> error
        # The order of assignment matters.

        try:
            derivative: Derivative = obj.__dict__[self.name]
        except KeyError:
            # derivative has not been assigned -> variable has not been assigned
            if isinstance(value, Derivative):
                # it refers to an outside Variable, let's assign that first
                setattr(obj, self.variable.name, value.variable)
            elif isinstance(value, Initial):
                # this creates an internal variable, which will be an error
                # if it is going to be assigned to an outside variable
                derivative: Derivative = getattr(obj, self.name)
                self._independent_units = units.derivative_implicit_dimensionality(
                    derivative, value
                )
                derivative.initial = value
        else:
            # derivative has been assigned -> variable has been assigned
            if isinstance(value, Initial):
                # existing derivative must be internal to replace its initial value
                if derivative.parent is not obj:
                    raise TypeError(
                        "derivative corresponds to an external variable, cannot change its initial condition here."
                    )
                else:
                    self._independent_units = units.derivative_implicit_dimensionality(
                        derivative, value
                    )
                    derivative.initial = value
            elif isinstance(value, Derivative) and value is not derivative:
                raise TypeError("assigned wrong derivative")

    def derive(self, *, initial: Initial | None = None) -> Derivative:
        if self.name == "":
            raise NameError("must assign this derivative to a variable first")
        return Derivative(self.variable, initial=initial, order=self.order + 1)

    def __lshift__(self, other) -> Equation:
        return Equation(self, other)

    def __hash__(self) -> int:
        return hash((self.variable, self.order))

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented

        return self.order == other.order and self.variable == other.variable

    def __repr__(self):
        return f"D({self.variable.name}, {self.order})"

    def __str__(self):
        s = super().__str__()
        if s == "":
            return repr(self)
        else:
            return s


@translate.register
def translate_variable_derivative(obj: Variable | Derivative, libsl: ModuleType) -> Any:
    if libsl is libabstract:
        return obj
    elif obj.initial is None:
        raise units.EvalUnitError
    else:
        return translate(obj.initial, libsl)


@units.strip_node.register
def strip_variable(node: Variable, stripper: units.UnitStripper) -> Variable:
    copy = node.__class__(initial=stripper.substitute(node.initial))
    for order, der in node.derivatives.items():
        copy.derivatives[order] = Derivative(
            copy, initial=stripper.substitute(der.initial), order=order
        )
    copy.equation_order = node.equation_order
    return copy


@dataclass
class Equation(Node):
    lhs: Derivative
    rhs: Initial | Value

    def __post_init__(self):
        self._independent_units = units.equation_implicit_dimensionality(
            self.lhs, self.rhs
        )

    def __set_name__(self, cls, name):
        super().__set_name__(cls, name)
        _assign_equation_order(variable=self.lhs.variable, order=self.lhs.order)

    def _copy_from(self, parent: Node):
        mapper = NodeMapper(parent)
        variable = mapper.get(self.lhs.variable)
        lhs = Derivative(variable, order=self.lhs.order)
        rhs = substitute(self.rhs, mapper)
        return self.__class__(lhs, rhs)

    def __repr__(self):
        return f"Equation({self.lhs} << {self.rhs})"

    def __hash__(self) -> int:
        return super().__hash__()


@dataclass
class EquationGroup(Node):
    equations: Sequence[Equation]

    def __init__(self, *equations: Equation):
        self.equations = equations

    def __set_name__(self, cls: Node, name: str):
        for eq in getattr(self, "equations", []):
            _assign_equation_order(variable=eq.lhs.variable, order=eq.lhs.order)
        super().__set_name__(cls, name)

    def _copy_from(self, parent: Node):
        return self.__class__(*(eq._copy_from(parent) for eq in self.equations))

    def __hash__(self) -> int:
        return super().__hash__()


@units.strip_node.register
def strip_equation(node: Equation, stripper: units.UnitStripper) -> Equation:
    return node.__class__(stripper.get(node.lhs), stripper.substitute(node.rhs))


@units.strip_node.register
def strip_equation_group(
    node: EquationGroup, stripper: units.UnitStripper
) -> EquationGroup:
    return node.__class__(*(strip_equation(eq, stripper) for eq in node.equations))


_RISING = {"gt": 1.0, "ge": 1.0, "lt": -1.0, "le": -1.0, "eq": 0.0}


def _call_parts(value: Any) -> tuple[str, str, tuple[Any, ...]] | None:
    """Namespace, name and arguments of a symbolic call, or None."""
    inner = get_symbolite_info(value).value
    if not isinstance(inner, Call):
        return None
    info = get_symbolite_info(inner)
    func = get_symbolite_info(info.func)
    return func.namespace, func.name, info.args


def _positive_when_true(condition: Any) -> Real:
    """An expression that is positive exactly where a condition is true.

    Comparisons ``a > b`` and ``a < b`` give ``a - b`` and ``b - a``,
    ``c1 & c2`` the minimum of both, ``c1 | c2`` the maximum, and ``~c`` the
    negation. The result crosses zero upwards when the condition becomes true.
    """
    parts = _call_parts(condition) if isinstance(condition, Boolean) else None
    match parts:
        case ("real", "gt" | "ge", (a, b)):
            return a - b
        case ("real", "lt" | "le", (a, b)):
            return b - a
        case ("boolean", "and_" | "or_" as name, (c1, c2)):
            g1, g2 = _positive_when_true(c1), _positive_when_true(c2)
            # Raises DimensionalityError if the two sides have different units.
            units.try_eval_units(g1 - g2)
            return (real.min if name == "and_" else real.max)(g1, g2)
        case ("boolean", "not_", (c,)):
            return -_positive_when_true(c)
    raise TypeError(
        "a combined Event trigger can only use <, <=, >, >= and &, |, ~; "
        f"got {_show(condition)}"
    )


def _show(expr) -> str:
    """Code for expr with the names of the components, not their default values."""
    names = {x: Real(str(x)) for x in yield_named(expr) if isinstance(x, Node)}
    return as_code(substitute(expr, names))


def _normalize_trigger(
    trigger: Any, direction: float | None
) -> tuple[Real | Number, float]:
    """Return g and the direction of the crossing that fires the event.

    A comparison ``a > b`` fires when it becomes true: g = a - b, rising.
    A combination of comparisons with ``&``, ``|`` and ``~`` also fires when it
    becomes true, with g from :func:`_positive_when_true`.
    """
    if isinstance(trigger, Boolean):
        if direction is not None:
            raise TypeError(
                "direction cannot be given with a comparison trigger, "
                "which already sets it: use `a > b` for rising and `a < b` for falling"
            )
        match _call_parts(trigger):
            case ("real", name, (a, b)) if name in _RISING:
                return a - b, _RISING[name]
            case ("boolean", "and_" | "or_" | "not_", _):
                return _positive_when_true(trigger), 1.0
        raise TypeError(
            "the trigger of an Event must be a comparison (a > b, a < b, a.eq(b)), "
            "a combination of comparisons with &, | and ~, "
            f"or an expression that crosses zero, got {_show(trigger)}"
        )
    if isinstance(trigger, bool) or not isinstance(trigger, Real | Number):
        raise TypeError(
            f"the trigger of an Event must be a comparison or a Real, got {trigger!r}"
        )
    return trigger, 0.0 if direction is None else float(np.sign(direction))


class Event(Node):
    """Change components when a condition is met during a simulation.

    Parameters
    ----------
    trigger
        A comparison, which fires the event when it becomes true:
        ``h < 0`` fires when h falls below 0, and ``T > T_high`` when T rises
        above T_high. ``a.eq(b)`` fires on crossings in either direction.
        Comparisons combined with ``&``, ``|`` and ``~`` fire when the
        combination becomes true: ``(t > 1) & (x < 2)``. Their sides must
        have the same units, since g is the minimum or maximum of them.
        Alternatively, an expression g that fires the event when it crosses zero,
        in the direction given by ``direction``.
        Being true at the initial time does not fire an event,
        since there is no crossing.
    changes
        Mapping from components to their new values, as in
        ``Simulator.with_values``. Targets can be Variables, Derivatives that are
        part of the state, and Parameters. Every value is computed with the values
        from just before the event, and all changes are applied together.

        A Variable or Derivative is reset to the value computed at the event.
        A Parameter follows the new expression from the event on, for instance
        ``{F: k * x**2}`` makes F follow k * x**2. With ``frozen=True`` the
        expression is evaluated at the event and the parameter keeps that number,
        as in SBML.
    direction
        Only for an expression trigger, following scipy's convention:
        positive fires when g goes from negative to positive, negative the
        other way, and 0 (the default) on both.
    terminal
        Stop the simulation after the event, and after applying its changes.
    frozen
        Evaluate parameter changes at the event and keep their values,
        instead of following the expressions.

    Events that fire at the same time are applied together, all reading the
    values from before the events, and must not change the same component to
    different values.
    """

    trigger: Boolean | Real | Number
    changes: dict[Variable | Derivative | Parameter, Initial | Value]
    g: Real | Number
    direction: float
    terminal: bool
    frozen: bool

    def __init__(
        self,
        trigger: Boolean | Real | Number,
        changes: Mapping[Variable | Derivative | Parameter, Initial | Value]
        | None = None,
        /,
        *,
        direction: float | None = None,
        terminal: bool = False,
        frozen: bool = False,
    ):
        if not isinstance(terminal, bool):
            raise NotImplementedError(
                "terminal must be True or False; stopping after a number of "
                "occurrences (terminal=n) is not supported yet"
            )
        self.trigger = trigger
        self._direction = direction
        self.g, self.direction = _normalize_trigger(trigger, direction)
        self.changes = dict(changes or {})
        self.terminal = terminal
        self.frozen = frozen

        for target, value in self.changes.items():
            if isinstance(target, Constant | Independent):
                raise TypeError(
                    f"{target} is a {type(target).__name__} and cannot be "
                    "changed by an event"
                )
            if not isinstance(target, Variable | Derivative | Parameter):
                raise TypeError(
                    "events can change Variables, Derivatives and Parameters, "
                    f"got {target!r}"
                )
            units.check_units(target, value)

        # Both sides of the comparison must have compatible units.
        units.try_eval_units(self.g)

    def _check_targets(self):
        for target in self.changes:
            if isinstance(target, Derivative):
                order = target.variable.equation_order
                if order is None or target.order >= order:
                    raise TypeError(
                        f"{target} is given by its equation and cannot be "
                        "changed by an event"
                    )

    def _copy_from(self, parent: Node):
        mapper = NodeMapper(parent)
        return self.__class__(
            substitute(self.trigger, mapper),
            {mapper.get(k): substitute(v, mapper) for k, v in self.changes.items()},
            direction=self._direction,
            terminal=self.terminal,
            frozen=self.frozen,
        )

    def __repr__(self):
        changes = ", ".join(f"{k}: {v}" for k, v in self.changes.items())
        return f"Event({self.trigger}, {{{changes}}})"

    def __hash__(self) -> int:
        return super().__hash__()


@units.strip_node.register
def strip_event(node: Event, stripper: units.UnitStripper) -> Event:
    return node.__class__(
        stripper.substitute(node.trigger),
        {stripper.get(k): stripper.substitute(v) for k, v in node.changes.items()},
        direction=node._direction,
        terminal=node.terminal,
        frozen=node.frozen,
    )


@overload
def assign(
    *,
    default: Initial | Value | None = None,
    constant: Literal[False] = False,
    init: bool = True,
) -> Parameter: ...


@overload
def assign(
    *,
    default: Initial | None = None,
    constant: Literal[True],
    init: bool = True,
) -> Constant: ...


def assign(*, default=None, constant: bool = False, init: bool = True):
    if constant:
        return Constant(default=default)
    else:
        return Parameter(default=default)


def initial(*, default: Initial | None = None, init: bool = True) -> Variable:
    return Variable(initial=default)


@units.register_with_pint
class Independent(Node, Real):
    def __init__(self, *, default: Initial | Value | None = 0):
        super().__init__()
        self.default = default
        units.check_units(self, default)

    def _copy_from(self, parent: Node):
        return self.__class__(default=substitute(self.default, NodeMapper(parent)))

    def __get__(self, obj: System | None, cls):
        if obj is None or obj.parent is None:
            return self

        independent = set(obj.parent._yield(self.__class__, recursive=False))
        match len(independent):
            case 0:
                raise NotImplementedError("set independent on parent")
            case 1:
                return independent.pop()
            case _:
                raise NotADirectoryError("more than one independent variable")

    def __set__(self, obj, value: Initial | Value):
        if isinstance(value, Independent):
            super().__set__(obj, value)
        elif isinstance(value, Initial | Value):
            # Get or create instance with getattr
            # Update initial value
            variable: Self = getattr(obj, self.name)
            units.check_units(variable, value)
            variable.default = value
        else:
            raise TypeError(f"unexpected type {type(value)} for {self.name}")

    def __hash__(self) -> int:
        return super().__hash__()

    def __eq__(self, other: object):
        if other.__class__ is not self.__class__:
            return NotImplemented

        return self.default == other.default and super().__eq__(other)


@translate.register
def translate_independent(obj: Independent, libsl: ModuleType) -> Any:
    if libsl is libabstract:
        return obj
    elif obj.default is None:
        raise units.EvalUnitError
    else:
        return translate(obj.default, libsl)


@units.strip_node.register
def strip_independent(node: Independent, stripper: units.UnitStripper) -> Independent:
    return node.__class__(default=stripper.substitute(node.default))


class OwnedNamerDict(dict):
    def __setitem__(self, key, value):
        if key in self:
            raise NameError(f"duplicate assignment to the same name: {key}")
        if isinstance(value, Node):
            value.__set_name__(None, key)
        return super().__setitem__(key, value)


class EagerNamer(type):
    _abstract: bool

    @classmethod
    def __prepare__(
        cls, name, bases: tuple[type, ...], *, abstract: bool = False, **kwargs
    ):
        # Only abstract Systems can be subclassed
        for base in bases:
            if isinstance(base, cls) and not base._abstract:
                raise TypeError(f"cannot subclass {base.__name__}")

        return OwnedNamerDict()

    def __new__(mcls, name, bases, namespace, *, abstract: bool = False, **kwargs):
        return super().__new__(mcls, name, bases, namespace, **kwargs)

    def __init__(self, name, bases, namespace, *, abstract: bool = False, **kwargs):
        super().__init__(name, bases, namespace)
        self._abstract = abstract

    def __str__(self):
        return _as_table(self, max_width=None).__str__()

    def __repr__(self):
        return _as_table(self, max_width=80 - 17).__repr__()

    def _repr_html_(self):
        return _as_table(self, max_width=80 - 17)._repr_html_()

    @property
    def variables(self):
        vars = list(self._yield(Variable))
        return xr.DataArray(
            data=vars,
            dims="variables",
            coords={"variables": [str(var) for var in vars]},
        )

    @property
    def parameters(self):
        params = list(self._yield(Parameter))
        return xr.DataArray(
            data=params,
            dims=["parameters"],
            coords={"parameters": [str(param) for param in params]},
        )


def _as_table(self: type[System], *, max_width: int | None) -> Table:
    from .printing.table import Table

    types = {
        "variables": list(self._yield(Variable)),
        "parameters": list(self._yield(Parameter | Constant)),
        "equations": list(self._yield(Equation | EquationGroup)),
    }
    if events := list(self._yield(Event)):
        types["events"] = events

    return Table(
        table=[
            [
                name,
                str(len(values)),
                _sequence_to_str(values, sep=", ", max_size=max_width),
            ]
            for name, values in types.items()
        ],
        headers=["type", "total", "names"],
        title=self.__name__,
    )


def _sequence_to_str(seq: Iterator, /, *, sep: str, max_size: int | None) -> str:
    if max_size is None:
        return sep.join(map(str, seq))

    count = 0
    tokens = []
    for token in map(str, seq):
        count += len(token) + len(sep)
        if count >= max_size:
            tokens.append("...")
            break
        tokens.append(token)
    return sep.join(tokens)


@dataclass_transform(
    kw_only_default=True,
    field_specifiers=(
        initial,
        assign,
    ),
)
@singledispatch
def get_default(node: Node) -> Node | Initial | None:
    return node


@get_default.register
def get_default_variable(node: Variable) -> Initial | None:
    return node.initial


@get_default.register
def get_default_parameter(node: Parameter | Constant) -> Initial | None:
    return node.default


class System(Node, metaclass=EagerNamer, abstract=True):
    parent: System
    _kwargs: dict
    _required: ClassVar[set[str]]
    _annotations: ClassVar[dict[str, type[Variable | Derivative | System]]]

    def __init_subclass__(cls, **kwargs) -> None:
        cls._annotations = get_annotations(cls)

        for k in ("_annotations", "_required", "_kwargs", "name", "parent"):
            del cls._annotations[k]

        # Check mismatched types and compute required
        parameters = []
        cls._required = set()
        mismatched_types: list[tuple[str, type, type]] = []
        for k, annotation in cls._annotations.items():
            v = getattr(cls, k)
            if not isinstance(v, annotation):
                mismatched_types.append((k, annotation, type(v)))

            default = get_default(v)

            if default is None:
                cls._required.add(k)
                default = inspect.Parameter.empty

            parameters.append(
                inspect.Parameter(
                    name=k,
                    kind=inspect.Parameter.KEYWORD_ONLY,
                    default=default,
                    annotation=annotation,
                )
            )

        if len(mismatched_types) > 0:
            raise TypeError(
                "\n".join(
                    [f"{k} expected {ann} got {t}" for k, ann, t in mismatched_types]
                )
            )

        cls.__signature__ = inspect.Signature(parameters)
        cls._independent_units = infer_independent_units(cls)

    def __getattribute__(self, name: str) -> Any:
        value = super().__getattribute__(name)
        if isinstance(value, Value) and not isinstance(value, Node):
            # Value is not a descriptor that knows how to recreate itself in the new instance,
            # but might have Nodes inside that need to be recreated.
            return substitute(value, NodeMapper(self))
        else:
            return value

    def __init__(self, *args, **kwargs):
        if len(args) > 0:
            raise TypeError("positional parameters are not allowed.")

        missing = self._required - kwargs.keys()
        if len(missing) > 0:
            raise TypeError("missing arguments:", missing)

        unexpected = kwargs.keys() - self._annotations.keys()
        if len(unexpected) > 0:
            raise TypeError("unexpected arguments:", unexpected)

        self._kwargs = kwargs
        for k, v in kwargs.items():
            setattr(self, k, v)
        # TODO: is it necessary to also check independent units when an instance is created, or is checking at class creation enough?
        if not any(map(_in_unfinished_class, kwargs.values())):
            self._independent_units = infer_independent_units(self)

    def _copy_from(self, parent: Node):
        # Create a new instance by replacing previous arguments,
        # which were saved in self._kwargs,
        # with the ones from the corresponding instance
        mapper = NodeMapper(parent)
        kwargs = {k: substitute(v, mapper) for k, v in self._kwargs.items()}
        return self.__class__(**kwargs)

    def __eq__(self, other: Self):
        """Check equality between Systems.

        Two Systems are equal if they:
        - are instances of the same class
        - have been instanced with the same arguments
        """
        if other.__class__ is not self.__class__:
            return NotImplemented

        return all(getattr(self, k) == getattr(other, k) for k in self._annotations)

    def __hash__(self) -> int:
        return super().__hash__()

    def __repr__(self):
        name = self.__class__.__name__
        kwargs = ",".join(f"{k}={v}" for k, v in self._kwargs.items())
        return f"{name}({kwargs})"


def _in_unfinished_class(value: Any) -> bool:
    """Whether a component belongs to a class that is still being defined.

    Its parent is not known yet, and the units of the equations can depend on it.
    The class checks the units of its subsystems when it is complete.
    """
    return isinstance(value, Value) and any(
        isinstance(x, Node) and x.parent is None and x.name != ""
        for x in yield_named(value)
    )


@units.strip_node.register
def strip_system(node: System, stripper: units.UnitStripper) -> System:
    cls = stripper.strip_class(node.__class__)
    return cls(**{k: stripper.substitute(v) for k, v in node._kwargs.items()})


def infer_independent_units(system: System | type[System]) -> pint.util.UnitsContainer:
    implicit_set = set()
    for obj in system._yield(Derivative | Equation | EquationGroup):
        if isinstance(obj, EquationGroup):
            for eq in obj.equations:
                if eq._independent_units is not units.MISSING:
                    implicit_set.add(eq._independent_units)
        else:
            if obj._independent_units is not units.MISSING:
                implicit_set.add(obj._independent_units)

    explicit_set = {
        getattr(indep.default, "dimensionality", None)
        for indep in system._yield(Independent)
    }
    dimensionality_set = implicit_set | explicit_set
    if len(dimensionality_set) > 1:
        raise pint.PintError(
            "Units are defined inconsistently. All derivatives must have dimensionality variable.dimensionality / indpendent.dimensionality, which is inferred by consensus if not explicitly defined."
        )
    elif len(dimensionality_set) < 1:
        return
    else:
        return dimensionality_set.pop()
