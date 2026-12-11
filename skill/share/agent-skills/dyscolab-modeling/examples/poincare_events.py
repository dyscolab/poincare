"""Events and piecewise expressions in poincare, checked against analytic solutions.

Shows: an Event that resets a variable (bouncing ball), an Event that switches a
parameter (thermostat), a terminal Event, and a piecewise right-hand side.
Requires poincare newer than 1.3.1.
"""

import numpy as np
import pint
from symbolite import real

from poincare import (
    Event,
    Independent,
    Parameter,
    Simulator,
    System,
    Variable,
    assign,
    initial,
    solvers,
)

u = pint.get_application_registry()
solver = solvers.LSODA(rtol=1e-9, atol=1e-12)


# 1. Bouncing ball: when h crosses 0 downwards, v becomes -e·v (its value at the bounce).
class Ball(System):
    h: Variable = initial(default=1 * u.m)
    v: Variable = initial(default=0 * u.m / u.s)
    g: Parameter = assign(default=9.8 * u.m / u.s**2)
    e: Parameter = assign(default=0.9)

    eq_h = h.derive() << v
    eq_v = v.derive() << -g
    bounce = Event(h < 0 * u.m, {v: -e * v})  # `<` means: fires on falling crossings


ball = Simulator(Ball).with_solver(solver).solve(save_at=np.linspace(0, 1.5, 301) * u.s)
t = ball.time.pint.dequantify().values
v = ball["v"].pint.dequantify().values
# The output has two rows at the bounce: the value before and the value after.
t_bounce = t[np.flatnonzero(np.diff(v) > 0)[0]]
np.testing.assert_allclose(t_bounce, np.sqrt(2 / 9.8), rtol=1e-6)
assert ball["h"].pint.dequantify().values.min() > -1e-6


# 2. Thermostat: events switch a parameter. Only the parameter's value changes, so the
#    simulator compiles once and `with_values` still works on the thresholds.
class Room(System):
    T: Variable = initial(default=20)
    heater: Parameter = assign(default=1)
    T_low: Parameter = assign(default=18)
    T_high: Parameter = assign(default=22)

    eq = T.derive() << -0.1 * (T - 10) + 3 * heater  # heater on: T → 40, off: T → 10
    turn_on = Event(T < T_low, {heater: 1})
    turn_off = Event(T > T_high, {heater: 0})


room = (
    Simulator(Room)
    .with_solver(solver)
    .with_times(save_at=np.linspace(0, 30, 301))
    .with_transform({"T": Room.T, "heater": Room.heater})
)
ds = room.solve()
t_off = 10 * np.log(20 / 18)  # 20 → 22 with the heater on
np.testing.assert_allclose(
    ds.time.values[np.argmax(ds.heater.values == 0)], t_off, rtol=1e-6
)
T = ds["T"].values
assert T.min() > 18 - 1e-6 and T.max() < 22 + 1e-6

wider = room.with_values({Room.T_high: 25}).solve()
assert wider["T"].values.max() > 24.9


# 3. Terminal event: stop the simulation when the condition is met.
class Decay(System):
    x: Variable = initial(default=1)
    eq = x.derive() << -x
    half = Event(x < 0.5, terminal=True)


stopped = Simulator(Decay).with_solver(solver).solve(save_at=np.linspace(0, 5, 51))
np.testing.assert_allclose(stopped.time.values[-1], np.log(2), rtol=1e-6)


# 4. piecewise: a switch inside an equation. Conditions on time or state are turned
#    into internal events, so the solver restarts at the switch instead of stepping
#    over the kink.
class Pulse(System):
    t = Independent(default=0)
    x: Variable = initial(default=0)
    eq = x.derive() << real.piecewise((1, t < 1), -1)  # +1 until t = 1, then -1
    # Equivalent with the two-branch shorthand: real.where(t < 1, 1, -1)


tt = np.linspace(0, 2, 21)
pulse = Simulator(Pulse).with_solver(solver).solve(save_at=tt)
np.testing.assert_allclose(pulse["x"].values, np.where(tt < 1, tt, 2 - tt), atol=1e-8)
