from __future__ import annotations

import warnings
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy import integrate
from scipy_events import (
    ChangeRecord,
    ChangeWhen,
    Event,
    EventLoopError,
    Events,
    Segment,
    SimultaneousChangeError,
    solve_ivp,
)
from scipy_events._core import _apply_simultaneous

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


def _make_change(func):
    """Change of scipy_events, with arguments (p, dy), from a compiled change."""

    def change(t, y, args):
        p, dy = args
        if func is None:
            return y, args
        y, p = func(t, y, p)
        return y, (p, dy)

    return change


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
                    change=_make_change(e.change),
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


def _with_names(
    error: EventLoopError | SimultaneousChangeError,
    problem: Problem,
    events: Sequence[Events] = (),
) -> Exception:
    """The error with the names of the events, and of the components they change."""
    names = _event_names(problem, events)
    involved = [names[i] for i in error.events]
    suffix = f"Events: {', '.join(involved)}."
    if isinstance(error, EventLoopError):
        return RuntimeError(f"{error} {suffix}")
    # The error has only the position of the array that they change. Events passed
    # to solve don't declare their changes.
    changes = [problem.event_changes.get(name, ()) for name in involved]
    shared = [str(k) for k in changes[0] if all(k in c for c in changes[1:])]
    if len(shared) == 0:
        return ValueError(f"{error} {suffix}")
    return ValueError(
        f"events fire at the same time t={float(error.t)!r} and change "
        f"{', '.join(shared)} to different values. {suffix}"
    )


def _solve_ivp_scipy(
    problem: Problem,
    method: type[integrate.OdeSolver],
    options: dict,
    *,
    save_at: NDArray | None = None,
    events: Sequence[Events] = (),
):
    if len(events) == 0 and len(problem.events) > 0:
        fixed = _fixed_stops(problem, save_at)
        if fixed is not None:
            segment = _solve_ivp_segment(method, options)
            return _solve_segments(*fixed, segment, save_at=save_at)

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
        raise _with_names(error, problem, events) from error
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
        event_times=_event_times(problem, solution.t_events[len(events) :]),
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


def _event_times(problem: Problem, t_events: Sequence) -> dict[str, NDArray]:
    return {
        e.name: np.asarray(t, dtype=float)
        for e, t in zip(problem.events, t_events)
        if not e.internal
    }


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

    # numbalsoda takes a single number for each tolerance.
    y, success = solver(
        rhs.address,
        problem.y,
        t_eval=save_at,
        data=problem.p,
        atol=float(np.min(atol)),
        rtol=float(np.min(rtol)),
    )
    if not success:
        raise RuntimeError("solver did not succeed.")
    return _transform(problem, Solution(save_at, y.T))


class _Stop(NamedTuple):
    """Events that fire together, at times known before integrating."""

    t: float
    t_after: float
    "Where the integration restarts: every event is strictly past its crossing."
    fired: list[tuple[int, float]]
    "Position of each event, and its time."


def _restart_time(g, t: float, side: float) -> float | None:
    """First time after t found with g on the given side, within rounding of t."""
    limit = 1024 * np.spacing(abs(t))
    step = np.spacing(abs(t))
    t_after = np.nextafter(t, np.inf)
    while np.sign(g(t_after)) != side:
        if step > limit:
            return None
        t_after = t + step
        step *= 2
    return float(t_after)


def _fixed_stops(
    problem: Problem, save_at: NDArray | None
) -> tuple[Problem, list[_Stop]] | None:
    """The stops for events that depend only on time, in increasing order.

    They are returned with the problem to integrate, where the modes at the initial
    time and an infinite final time are replaced. Returns None if the crossings are
    not known before integrating, or in the few cases that are left to the root
    search of scipy_events, which also explains wrong times.
    """
    if problem.event_roots is None:
        return None
    if save_at is not None:
        if np.ndim(save_at) != 1 or len(save_at) == 0 or np.any(np.diff(save_at) <= 0):
            return None
        if save_at[0] < problem.t[0] or save_at[-1] > problem.t[1]:
            return None
        if np.isposinf(problem.t[1]):
            problem = replace(problem, t=(problem.t[0], float(save_at[-1])))
    if not (np.all(np.isfinite(problem.t)) and problem.t[0] < problem.t[1]):
        return None
    t_start, t_end = problem.t
    y, p = problem.y, problem.p

    crossings: list[tuple[float, float, int]] = []
    at_start = False
    for i, (e, roots) in enumerate(zip(problem.events, problem.event_roots(p))):
        if np.any(np.isnan(roots)):
            return None
        roots = np.unique(roots[np.isfinite(roots)])
        if roots.size == 0:
            continue
        if t_start in roots:
            if e.internal:
                at_start = True
            elif e.direction == 0:
                return None

        def g(t, e=e):
            return e.g(t, y, p)

        # g keeps its sign between roots.
        between = [
            roots[0] - max(1.0, abs(roots[0])),
            *(roots[:-1] + np.diff(roots) / 2),
            roots[-1] + max(1.0, abs(roots[-1])),
        ]
        sides = [np.sign(g(t)) for t in between]
        for root, before, after in zip(roots, sides[:-1], sides[1:]):
            if not t_start < root <= t_end:
                continue
            if before == 0 or after == 0 or np.isnan(before + after):
                return None
            if before == after or e.direction == -after:
                continue
            t_after = _restart_time(g, root, after)
            if t_after is None:
                return None
            crossings.append((float(root), t_after, i))

    if at_start:
        # The condition can change its value right after the start.
        assert problem.mode_init is not None
        p = problem.mode_init(np.nextafter(t_start, np.inf), y, p)

    stops: list[_Stop] = []
    for t, t_after, i in sorted(crossings):
        if len(stops) > 0 and t <= stops[-1].t_after:
            last = stops[-1]
            stops[-1] = _Stop(last.t, max(last.t_after, t_after), [*last.fired, (i, t)])
        else:
            stops.append(_Stop(t, t_after, [(i, t)]))

    for stop in stops:
        fired = [problem.events[i] for i, _ in stop.fired]
        if len(fired) > 1 and any(e.terminal and e.change is None for e in fired):
            return None
    return replace(problem, p=p), stops


type _Segment = Callable[
    [Problem, float, float, NDArray, NDArray, NDArray | None], tuple[NDArray, NDArray]
]
"""Integrates from t0 to t1: (problem, t0, t1, y0, p, t_eval) -> (t, y).

y has a row for each time. Without t_eval, t has the steps of the solver. Either
way, the last row is at t1.
"""


def _solve_ivp_segment(method: type[integrate.OdeSolver], options: dict) -> _Segment:
    def segment(problem, t0, t1, y0, p, t_eval):
        def rhs(t, y):
            # A new array in each call, as in _solve_ivp_scipy.
            return problem.rhs(t, y, p, np.empty_like(y))

        first_step = options.get("first_step")
        if first_step is not None:
            first_step = min(first_step, t1 - t0)
        solution = integrate.solve_ivp(
            rhs,
            (t0, t1),
            y0,
            method=method,
            t_eval=t_eval,
            **(options | {"first_step": first_step}),
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        return solution.t, solution.y.T

    return segment


def _odeint_segment(options: dict) -> _Segment:
    def segment(problem, t0, t1, y0, p, t_eval):
        # Conditions are only constant up to t1: do not step past it.
        return t_eval, _run_odeint(problem, t_eval, y0, p, tcrit=[t1], **options)

    return segment


_ODEINT_MAX_STEPS = 100_000
"Between two output points. The default of odeint is 500."


def _within_rounding(t0: float, t):
    """Whether t is so close to t0 that solvers can fail to integrate between them."""
    return np.abs(t - t0) <= 16 * np.finfo(float).eps * np.maximum(abs(t0), np.abs(t))


def _euler_step(problem: Problem, t: NDArray, y0: NDArray, p: NDArray) -> NDArray:
    """Solution at times within rounding of t[0]."""
    dy = np.asarray(problem.rhs(t[0], y0, p, np.empty_like(y0)))
    return y0 + dy * (t - t[0])[:, None]


def _run_odeint(problem: Problem, t: NDArray, y0: NDArray, p: NDArray, **options):
    """odeint from t[0], raising RuntimeError if it stops before the end.

    odeint only warns, and fills the rest of the output with arbitrary values.
    It is not solved again with solve_ivp, since LSODA never ends there when the
    solution diverges.
    """
    # LSODA cannot start if the first point is within rounding of the initial time.
    near = _within_rounding(t[0], t)
    if y0.size == 0 or np.all(near):
        return _euler_step(problem, t, y0, p)
    if np.count_nonzero(near) > 1:
        y_near = _euler_step(problem, t[near], y0, p)
        rest = np.concatenate([t[:1], t[~near]])
        y = _run_odeint(problem, rest, y0, p, **options)
        return np.concatenate([y_near, y[1:]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", integrate.ODEintWarning)
        y, info = integrate.odeint(
            problem.rhs,
            tfirst=True,
            t=t,
            y0=y0,
            args=(p, np.empty_like(problem.y)),
            full_output=True,
            mxstep=_ODEINT_MAX_STEPS,
            **options,
        )
    message = info["message"]
    if message == "Integration successful.":
        return y
    if message.startswith("Excess work"):
        raise RuntimeError(
            f"odeint took more than {_ODEINT_MAX_STEPS} steps between two points of "
            "save_at. If the solution does not diverge, add more points to save_at, "
            "or use another solver, such as solvers.BDF() or "
            'solvers.LSODA(implementation="LSODA"), which have no limit of steps.'
        )
    raise RuntimeError(
        f"odeint failed: {message} If the solution does not diverge, change the "
        "tolerances, or use another solver, such as solvers.BDF()."
    )


def _solve_segments(
    problem: Problem,
    stops: Sequence[_Stop],
    integrate_segment: _Segment,
    *,
    save_at: NDArray | None,
) -> Solution:
    """Integrate from each stop to the next, applying the events at each one."""
    events = problem.events
    mode_init = problem.mode_init
    t0, t_end = problem.t
    y0, p = problem.y, problem.p

    ts: list[NDArray] = []
    ys: list[NDArray] = []
    segments: list[Segment] = []
    changes: list[ChangeRecord] = []
    t_events: list[list[float]] = [[] for _ in events]
    y_events: list[list[NDArray]] = [[] for _ in events]
    n_points = 0
    n_saved = 0

    def add_rows(t: NDArray, y: NDArray):
        nonlocal n_points
        ts.append(t)
        ys.append(y)
        segments.append(Segment(start=n_points, stop=n_points + len(t), args=(p, None)))
        n_points += len(t)

    def take_saved(t: float, side: Literal["left", "right"]) -> NDArray:
        """Points of save_at up to t that are not in the output yet."""
        nonlocal n_saved
        assert save_at is not None
        start, n_saved = n_saved, max(n_saved, int(np.searchsorted(save_at, t, side)))
        return save_at[start:n_saved]

    def integrate_until(t1: float) -> NDArray:
        """Integrate from t0 to t1, add the rows between them, and return y(t1)."""
        if save_at is None:
            saved = None
            t_eval = None
        else:
            saved = take_saved(t1, "right")
            t_eval = np.unique(np.concatenate([[t0], saved, [t1]]))

        if _within_rounding(t0, t1):
            t = np.unique([t0, t1]) if t_eval is None else t_eval
            y = _euler_step(problem, t, y0, p)
        else:
            t, y = integrate_segment(problem, t0, t1, y0, p, t_eval)

        if saved is None:
            add_rows(t, y)
        else:
            add_rows(saved, y[np.searchsorted(t, saved)])
        return y[-1].copy()

    terminal = False
    for stop in stops:
        fired = [i for i, _ in stop.fired]
        for i, t in stop.fired:
            t_events[i].append(t)
        if not any(
            events[i].internal or events[i].terminal or events[i].change is not None
            for i in fired
        ):
            continue  # only recorded

        y_stop = integrate_until(stop.t)
        for i in fired:
            y_events[i].append(y_stop)
        if save_at is not None:
            # Points between the event and the restart have the values from before.
            skipped = take_saved(stop.t_after, "left")
            if len(skipped) > 0:
                add_rows(skipped, np.tile(y_stop, (len(skipped), 1)))

        old_p = p
        y0 = y_stop
        changing = [i for i in fired if events[i].change is not None]
        if len(changing) > 0:
            try:
                y0, (p, _) = _apply_simultaneous(
                    [
                        ChangeWhen(
                            condition=events[i].g, change=_make_change(events[i].change)
                        )
                        for i in changing
                    ],
                    changing,
                    stop.t_after,
                    y_stop,
                    (p, None),
                )
            except SimultaneousChangeError as error:
                raise _with_names(error, problem) from error
        if mode_init is not None:
            p = mode_init(stop.t_after, y0, p)
        if len(changing) > 0:
            changes.append(
                ChangeRecord(
                    t=stop.t,
                    y=y_stop,
                    t_after=stop.t_after,
                    y_after=y0,
                    args=(old_p, None),
                    args_after=(p, None),
                    events=tuple(changing),
                )
            )
        t0 = stop.t_after
        terminal = any(events[i].terminal for i in fired)
        if terminal:
            break
    if not terminal and t0 <= t_end:
        integrate_until(t_end)

    solution = SimpleNamespace(
        segments=segments,
        changes=changes,
        status=int(terminal),
        t_events=t_events,
        y_events=y_events,
    )
    transformed = _transform_segments(
        problem, solution, np.concatenate(ts), np.concatenate(ys).T, n_raw=0
    )
    return replace(transformed, event_times=_event_times(problem, t_events))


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
                "atol": problem.state_atol(self.atol),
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

    With ``save_at``, it uses ``odeint`` when possible, which is faster: without events,
    or if all of them, including the conditions of piecewise expressions, happen at
    times that are known before integrating (``t > t_on``). Otherwise, it uses
    ``solve_ivp``. ``implementation="LSODA"`` always uses ``solve_ivp``, and
    ``implementation="odeint"`` raises an error if ``odeint`` cannot be used.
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
                if save_at is None:
                    raise TypeError("provide an array of evaluation points for odeint")
                solution = None
                if len(events) == 0:
                    solution = self._odeint(problem, save_at=save_at)
                if solution is None:
                    raise TypeError(
                        "odeint only supports events at times known before "
                        "integrating, with save_at strictly increasing and within "
                        "t_span: " + ", ".join(_event_names(problem, events))
                    )
                return solution
            case "numbalsoda":
                from numbalsoda import lsoda

                return _solve_numbalsoda(
                    problem,
                    lsoda,
                    save_at=save_at,
                    events=events,
                    rtol=self.rtol,
                    atol=problem.state_atol(self.atol),
                )
            case None:
                if save_at is not None and len(events) == 0:
                    solution = self._odeint(problem, save_at=save_at)
                    if solution is not None:
                        return solution
                return self._LSODA(problem, save_at=save_at, events=events)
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
                "atol": problem.state_atol(self.atol),
                "first_step": self.first_step,
                "max_step": self.max_step,
                "min_step": self.min_step,
            },
            save_at=save_at,
            events=events,
        )

    def _odeint(self, problem: Problem, *, save_at: NDArray) -> Solution | None:
        """Solve with odeint, or return None if it does not support the events."""
        options = {
            "atol": problem.state_atol(self.atol),
            "rtol": self.rtol,
            "h0": self.first_step if self.first_step is not None else 0,
            "hmin": self.min_step,
            "hmax": self.max_step if self.max_step is not np.inf else 0,
        }
        if len(problem.events) > 0:
            fixed = _fixed_stops(problem, save_at)
            if fixed is None:
                return None
            return _solve_segments(*fixed, _odeint_segment(options), save_at=save_at)

        # odeint takes t[0] as the initial time, so the t_span bounds are added
        # to the evaluation points when missing and removed from the output.
        t_start, t_end = problem.t
        add_start = save_at[0] != t_start
        add_end = np.isfinite(t_end) and save_at[-1] != t_end
        t = np.concatenate(
            [[t_start] if add_start else [], save_at, [t_end] if add_end else []]
        )
        y = _run_odeint(problem, t, problem.y, problem.p, **options)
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
                    atol=problem.state_atol(self.atol),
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
