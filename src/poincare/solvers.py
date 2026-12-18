from __future__ import annotations

import weakref
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, Protocol, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy import integrate
from scipy_events import (
    ChangeWhen,
    Event,
    EventLoopError,
    Events,
    SimultaneousChangeError,
    solve_ivp,
)

from .types import Array1d

if TYPE_CHECKING:
    from .simulator import Problem


__all__ = [
    "BDF",
    "DOP853",
    "LSODA",
    "RK23",
    "RK45",
    "Radau",
]

_cache = weakref.WeakKeyDictionary()


class Solver(Protocol):
    @property
    def atol(self) -> float | Array1d: ...

    @property
    def rtol(self) -> float | Array1d: ...

    def __call__(
        self,
        problem: Problem,
        *,
        save_at: Array1d | None = None,
        events: Sequence[Events] = (),
    ) -> Solution: ...


@dataclass
class Solution:
    t: Array1d
    y: Array1d
    t_events: Sequence[Array1d] = ()
    y_events: Sequence[Array1d] = ()
    event_times: Mapping[str, Array1d] = field(default_factory=dict)
    "Times at which each event of the system fired, by name."
    event_rows: Array1d | None = None
    "Which rows were added at changes and terminal stops (not solver or save_at points)."


def _event_names(problem: Problem, events: Sequence[Events]) -> list[str]:
    return [
        *(f"events[{i}]" for i in range(len(events))),
        *(e.name for e in problem.events),
    ]


def _system_events(problem: Problem) -> list[Events]:
    """scipy_events events for the events compiled with the system.

    scipy_events solves the changes with the same condition object together.
    """

    def make_condition(g):
        def condition(t, y, p, dy):
            return g(t, y, p)

        return condition

    conditions = {id(e.g): make_condition(e.g) for e in problem.events}

    def stops_with_others(e) -> bool:
        """Whether another event stops the solver at every crossing of this one."""
        return any(
            e.g is other.g
            and (other.internal or other.change is not None)
            and other.direction in (0, e.direction)
            for other in problem.events
        )

    def change(func):
        def change(t, y, args):
            p, dy = args
            if func is None:
                return y, args
            y, p = func(t, y, p)
            return y, (p, dy)

        return change

    out: list[Events] = []
    for e in problem.events:
        condition = conditions[id(e.g)]
        # An event without changes is only recorded, without stopping the solver,
        # unless it can be merged with one that stops it anyway.
        if (
            e.change is None
            and not e.internal
            and (e.terminal or not stops_with_others(e))
        ):
            out.append(
                Event(
                    condition=condition,
                    terminal=e.terminal,
                    direction=e.direction,
                )
            )
        else:
            out.append(
                ChangeWhen(
                    condition=condition,
                    change=change(e.change),
                    direction=e.direction,
                    terminal=e.terminal,
                    zero_side=e.zero_side,
                )
            )
    return out


def _after_changes(problem: Problem):
    mode_init = problem.mode_init
    if mode_init is None:
        return None

    def after_changes(t, y, args):
        p, dy = args
        return y, (mode_init(t, y, p), dy)

    return after_changes


def _solve_ivp_scipy(
    problem: Problem,
    method: type[integrate.OdeSolver],
    options: dict,
    *,
    save_at: NDArray | None = None,
    events: Sequence[Events] = (),
):
    dy = np.empty_like(problem.y)
    _rhs = problem.rhs

    def rhs(t, y, p, dy):
        # scipy keeps the arrays it receives (for example f(t, y) while it
        # estimates a Jacobian by finite differences), so each call fills a
        # new array instead of the shared dy buffer.
        return _rhs(t, y, p, np.empty_like(y))

    all_events = [*events, *_system_events(problem)]
    try:
        solution = solve_ivp(
            rhs,
            problem.t,
            problem.y,
            method=method,
            t_eval=save_at,
            args=(problem.p, dy),
            events=all_events,
            after_changes=_after_changes(problem),
            **options,
        )
    except (EventLoopError, SimultaneousChangeError) as error:
        names = _event_names(problem, events)
        involved = ", ".join(names[i] for i in error.events)
        new_type = RuntimeError if isinstance(error, EventLoopError) else ValueError
        raise new_type(f"{error} Events: {involved}.") from error
    except ValueError as error:
        # scipy's root finding for an event, when a condition stays within rounding
        # of zero: the solution slides along a threshold or events accumulate.
        if "f(a) and f(b) must have different signs" not in str(error):
            raise
        names = ", ".join(_event_names(problem, events))
        raise RuntimeError(
            "an event could not be located: a condition stays within rounding of "
            "its threshold, which happens when the solution slides along it or "
            f"events accumulate. Events: {names}."
        ) from error
    if solution.status == -1:
        raise RuntimeError(solution.message)

    t = np.asarray(solution.t)
    y = np.asarray(solution.y).reshape(len(problem.y), -1)
    if len(problem.events) == 0:
        transformed = _transform(problem, Solution(t, y))
    else:
        transformed = _transform_segments(problem, solution, t, y, n_raw=len(events))

    transformed = replace(
        transformed,
        event_times={
            e.name: np.asarray(solution.t_events[len(events) + i], dtype=float)
            for i, e in enumerate(problem.events)
            if not e.internal
        },
    )

    if len(events) > 0:
        transformed_events = [
            _transform(
                problem,
                solution=Solution(
                    np.asarray(t_event),
                    np.asarray(y_event).reshape(-1, len(problem.y)).T,
                ),
            )
            for t_event, y_event in zip(
                solution.t_events[: len(events)], solution.y_events[: len(events)]
            )
        ]
        transformed = replace(
            transformed,
            t_events=[event.t for event in transformed_events],
            y_events=[event.y for event in transformed_events],
        )
    return transformed


def _transform_segments(problem: Problem, solution, t, y, *, n_raw: int) -> Solution:
    """Transform each segment with its parameters, and add rows at user changes.

    At every change made by an event of the system, the output has the values
    from before the change at the event time and the values from after it at the
    time where the integration restarted, so the time index stays increasing.
    A terminal event adds a row at the time where it stopped the integration.
    """
    ts, outs = [], []
    for segment in solution.segments:
        if segment.stop > segment.start:
            sl = slice(segment.start, segment.stop)
            ts.append(t[sl])
            outs.append(_transform_values(problem, t[sl], y[:, sl], segment.args[0]))
    n_points = sum(map(len, ts))

    user = {
        n_raw + i
        for i, e in enumerate(problem.events)
        if e.changes_state and e.change is not None
    }
    for record in solution.changes:
        if user.isdisjoint(record.events):
            continue
        for t_row, y_row, args in (
            (record.t, record.y, record.args),
            (record.t_after, record.y_after, record.args_after),
        ):
            t_row = np.atleast_1d(t_row)
            ts.append(t_row)
            outs.append(
                _transform_values(
                    problem, t_row, np.asarray(y_row).reshape(-1, 1), args[0]
                )
            )

    if solution.status == 1 and solution.segments:
        # A terminal event without changes leaves no record: add the stop row.
        args = solution.segments[-1].args
        for i, e in enumerate(problem.events):
            t_events = solution.t_events[n_raw + i]
            if e.terminal and e.change is None and np.size(t_events) > 0:
                t_row = np.atleast_1d(t_events[-1])
                y_row = np.asarray(solution.y_events[n_raw + i][-1]).reshape(-1, 1)
                ts.append(t_row)
                outs.append(_transform_values(problem, t_row, y_row, args[0]))

    if len(ts) == 0:
        return Solution(np.asarray([]), np.empty((0, len(problem.scale))))
    t_all = np.concatenate(ts)
    out_all = np.concatenate(outs, axis=0)
    added = np.arange(t_all.size) >= n_points
    # Rows from the changes repeat points of the segments when save_at is None:
    # the first occurrence, a point of a segment, is kept.
    t_unique, index = np.unique(t_all, return_index=True)
    return Solution(t_unique, out_all[index], event_rows=added[index])


def _transform_values(problem: Problem, t, y, p) -> NDArray:
    out = np.empty((np.size(t), len(problem.scale)))
    return problem.transform(t, y, p, out.T).T


def _transform(problem: Problem, solution: Solution) -> Solution:
    out = np.empty(
        (solution.t.size, len(problem.scale)),
        # dtype=solution.y.dtype, # TODO: always cast to float? Or configurable type?
    )
    out = problem.transform(
        solution.t,
        solution.y,
        problem.p,
        out.T,
    ).T
    return replace(solution, y=out)


def _transform_events(
    problem: Problem, solution: Solution, events: Iterable[Events]
) -> Solution:
    out = np.empty(
        (solution.t_events.size, len(problem.scale)),
        dtype=solution.y_events.dtype,
    )
    out = problem.transform(
        solution.t_events,
        solution.y_events.T,
        problem.p,
        out.T,
    ).T
    return replace(solution, y=out, t=solution.t_events)


def _solve_numbalsoda(
    problem: Problem,
    solver,
    *,
    save_at: NDArray | None = None,
    events: Sequence[Events],
    atol: float | NDArray,
    rtol: float | NDArray,
):
    if len(events) > 0 or len(problem.events) > 0:
        raise TypeError(
            "events are not supported by numbalsoda: "
            + ", ".join(_event_names(problem, events))
        )
    if save_at is None:
        raise TypeError("provide an array of evaluation points for numbalsoda")

    from numba import TypingError, cfunc
    from numbalsoda import lsoda_sig

    _rhs = problem.rhs
    try:
        rhs = _cache[_rhs]
    except KeyError:
        try:

            @cfunc(lsoda_sig)
            def rhs(t, u, du, p):
                _rhs(t, u, p, du)

            _cache[_rhs] = rhs
        except TypingError:
            raise TypingError("are you using Backend.NUMBA?") from None

    y, success = solver(
        rhs.address,
        problem.y,
        t_eval=save_at,
        data=problem.p,
        atol=atol,
        rtol=rtol,
    )
    if not success:
        raise RuntimeError("solver did not succeed.")
    return _transform(problem, Solution(save_at, y.T))


@dataclass(frozen=True, kw_only=True)
class _Base:
    # Relative and absolute tolerences
    rtol: float | NDArray = 1e-3
    atol: float | NDArray = 1e-6
    # Step size. By default, determined by the solver.
    first_step: float | None = None
    max_step: float = np.inf

    def __init_subclass__(cls, *, solver: type[integrate.OdeSolver]) -> None:
        cls._solver_class = solver
        assert cls.__name__ in __all__, cls.__name__

    def __call__(
        self,
        problem: Problem,
        *,
        save_at: NDArray | None = None,
        events: Sequence[Events] = (),
    ):
        return _solve_ivp_scipy(
            problem,
            self._solver_class,
            options={
                "rtol": self.rtol,
                "atol": self.atol,
                "first_step": self.first_step,
                "max_step": self.max_step,
            },
            save_at=save_at,
            events=events,
        )


@dataclass(frozen=True, kw_only=True)
class LSODA(_Base, solver=integrate.LSODA):
    """Adams/BDF method with automatic stiffness detection and switching.

    This is a wrapper to SciPy's LSODA, which in turn is a wrapper of ODEPACK's Fortran solver.
    """

    min_step: float = 0
    implementation: Literal["LSODA", "odeint", "numbalsoda"] | None = None

    def __call__(
        self,
        problem: Problem,
        *,
        save_at: NDArray | None = None,
        events: Sequence[Events] = (),
    ):
        match self.implementation:
            case "LSODA":
                return self._LSODA(problem, save_at=save_at, events=events)
            case "odeint":
                if len(events) > 0 or len(problem.events) > 0:
                    raise TypeError(
                        "events are not supported by odeint: "
                        + ", ".join(_event_names(problem, events))
                    )
                if save_at is None:
                    raise TypeError("provide an array of evaluation points for odeint")
                return self._odeint(problem, save_at=save_at)
            case "numbalsoda":
                from numbalsoda import lsoda

                return _solve_numbalsoda(
                    problem,
                    lsoda,
                    save_at=save_at,
                    events=events,
                    rtol=self.rtol,
                    atol=self.atol,
                )
            case None:
                if (
                    problem.t[0] != 0
                    or save_at is None
                    or len(events) > 0
                    or len(problem.events) > 0
                ):
                    return self._LSODA(problem, save_at=save_at, events=events)
                else:
                    return self._odeint(problem, save_at=save_at)
            case _:
                assert_never(self.implementation)

    def _LSODA(
        self,
        problem: Problem,
        *,
        save_at: NDArray | None = None,
        events: Sequence[Events] = (),
    ):
        return _solve_ivp_scipy(
            problem,
            self._solver_class,
            options={
                "rtol": self.rtol,
                "atol": self.atol,
                "first_step": self.first_step,
                "max_step": self.max_step,
                "min_step": self.min_step,
            },
            save_at=save_at,
            events=events,
        )

    def _odeint(
        self,
        problem: Problem,
        *,
        save_at: NDArray,
    ):
        # odeint takes t[0] as the initial time, so the t_span bounds are added
        # to the evaluation points when missing and removed from the output.
        t_start, t_end = problem.t
        add_start = save_at[0] != t_start
        add_end = np.isfinite(t_end) and save_at[-1] != t_end
        t = np.concatenate(
            [[t_start] if add_start else [], save_at, [t_end] if add_end else []]
        )
        dy = np.empty_like(problem.y)
        y = integrate.odeint(
            problem.rhs,
            tfirst=True,
            t=t,
            y0=problem.y,
            args=(problem.p, dy),
            atol=self.atol,
            rtol=self.rtol,
            h0=self.first_step if self.first_step is not None else 0,
            hmin=self.min_step,
            hmax=self.max_step if self.max_step is not np.inf else 0,
        )
        y = y[int(add_start) : len(t) - int(add_end)]
        return _transform(problem, Solution(save_at, y.T))


@dataclass(frozen=True, kw_only=True)
class RK23(_Base, solver=integrate.RK23):
    """Explicit Runge-Kutta method of order 3(2).

    This is a wrapper to SciPy's RK23.
    """


@dataclass(frozen=True, kw_only=True)
class RK45(_Base, solver=integrate.RK45):
    """Explicit Runge-Kutta method of order 5(4).

    This is a wrapper to SciPy's RK45.
    """


@dataclass(frozen=True, kw_only=True)
class DOP853(_Base, solver=integrate.DOP853):
    """Explicit Runge-Kutta method of order 8.

    This is a wrapper to SciPy's DOP853.
    """

    implementation: Literal["scipy", "numbalsoda"] = "scipy"

    def __call__(
        self,
        problem: Problem,
        *,
        save_at: NDArray | None = None,
        events: Sequence[Events] = (),
    ):
        match self.implementation:
            case "scipy":
                return super().__call__(problem, save_at=save_at, events=events)
            case "numbalsoda":
                from numbalsoda import dop853

                return _solve_numbalsoda(
                    problem,
                    dop853,
                    save_at=save_at,
                    events=events,
                    rtol=self.rtol,
                    atol=self.atol,
                )
            case _:
                assert_never(self.implementation)


@dataclass(frozen=True, kw_only=True)
class Radau(_Base, solver=integrate.Radau):
    """Implicit Runge-Kutta method of Radau IIA family of order 5.

    This is a wrapper to SciPy's Radau.
    """


@dataclass(frozen=True, kw_only=True)
class BDF(_Base, solver=integrate.BDF):
    """Implicit method based on backward-differentiation formulas.

    This is a wrapper to SciPy's BDF.
    """
