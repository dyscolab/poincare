# Changelog

## Unreleased

- Added `Event(trigger, changes, *, direction, terminal, frozen)`, declared in a `System` like an equation. A comparison trigger (`x > 1`) fires on crossings in its direction; a real trigger fires when it crosses zero. Changes reset variables and derivatives, and switch parameters, which follow their new expression unless `frozen=True`. Simultaneous events apply together, and `terminal=True` stops the simulation. The output has the values before and after each change. Events are compiled with the system, so `with_values` still works, and they are listed in reports. Requires `scipy-events` with change semantics (unreleased).
- `piecewise` and `where` from symbolite can be used in equations. Conditions on time or state are turned into internal events, so solvers restart at each switch. `Simulator(..., lock_conditions=False)` turns this off.
- fix: `solve(events=...)` with more than one `scipy_events` event raised `TypeError`.
- `with_values` can change the initial value of a variable whose default depends on other variables, and set initial values to such expressions.
- fix: defaults that are expressions of numbers only, such as `real.exp(0)`, no longer raise `KeyError`.
- fix: `with_values` checks units against the units of the default when the default is an expression. Quantities were rejected, and plain numbers were accepted for defaults with units.
- `Simulator` requires values only for the components the simulation uses: the state, the parameters of the equations, the outputs, and the components their values depend on. A parameter or variable that nothing uses can be left without a value.
- Reports break long equations into lines that fit in the page, and split long lists of equations and long tables.
- fix: reports of models with names such as `a__b` or `a_` compile. Names with more than two underscores, or with consecutive ones, are written literally instead of with nested subscripts.
- fix: models with hundreds of equations or reactions for the same variable no longer raise `RecursionError`.
- fix: initial values and parameters are calculated with floats. Expressions such as `10**n` with `n = -3`, or functions of a `Fraction`, raised an error, and large integer powers overflowed.
- fix: equations that divide by zero at the default values, such as `x / (x + y)` with both at 0, no longer raise `ZeroDivisionError` when the model is created. Their units are checked with other values.
- fix: a component that nothing uses no longer stops the simulation if it cannot be evaluated.
- `Simulator.solve` raises an error if an equation is undefined (NaN) at the initial values, instead of returning NaN.
- fix: `with_values` changes parameters that only the outputs of `with_transform` use. They kept their default value.
- The "Missing initial value" error lists every missing value at once instead of only the first.

## 1.3.1

- fix: `strip_units` works on systems whose subsystems contain reactions. A bare `Reactant(...)` passed to a reaction now belongs to that reaction, so it is rebuilt when the subsystem is instantiated.

## 1.3.0

- Breaking: reworked fits. `fit_result` returns a `FitResult` (dict of best values with the covariance in `.pcov`) and is exported from `poincare.analysis`. Added `sigma=`, `Fitter` (several targets with shared parameters), `fit_steady_state`, `ToleranceWarning` and `CovarianceWarning`.
- Breaking: removed the ignored `Simulator(solver=)` (use `with_solver`) and `SteadyState.solve(values=)` (use `sim.with_values(values)`).
- Added `Simulator.with_times` and `RebopSimulator.with_times` to store simulation times on the simulator. `solve` and `interact` fall back to the stored times. `t_span` defaults to `(save_at[0], save_at[-1])`.
- Equations and transforms accept explicit pint quantities and units. They are checked when the `System` is created and converted to base units when compiling. Added `units.strip_quantities` and `strip_units`.
- `RebopSimulator`: added `n_runs` (averaged repeated runs), `with_transform`, `Parameter`s as constant species, and dimensionless initial values such as `u.count`. Non-dimensionless initial values raise `DimensionalityError`.
- `notebook_report` takes the same arguments as `model_report`, plus custom `sections`.
- Bundled the `dyscolab-modeling` agent skill, with `python -m poincare.skill install` and `check`.
- Missing initial values or parameter defaults are reported when solving, so they can be supplied with `with_values`.
- Only abstract `System`s can be subclassed.
- fix: scipy solvers no longer share the derivative buffer, which corrupted finite-difference Jacobians (`BDF` and `Radau` failed on stiff systems).
- fix: `RebopSimulator` passes numeric `MassAction` rates as numbers, preventing negative counts.
- fix: reports render defaults in LaTeX (expressions, quantities, derivative initial values), list parameters that depend on variables or time, and no longer crash on variables without an equation.
- fix: the `numba` backend compiles with symbolite's `libnumba`.
- fix: transform outputs are always floats.

## 1.2.0

- Breaxing: Simulation time (`save_at` and `upto_t`) dimensionality is now enforced with errors instead of warnings.
- Breaking: Simulation times are now set on simulator with `with_values` instead of at simualtion time, solvers an transform get a similar API. All simulation functions now take simulators as inputs.
- Added `fit_result` to `analysis`.
- fix: normalize_eq in `printing.latex` can now handle equations which compile to `str` instead of `LatexExpr`.

## 1.1.2

- Independent variable units are now inferred from equations and derivatives.
- Units in save_at are now handled properly, raises `FutureWarning` if they don't match the implicit units.

## 1.1.1

- Fix: transform now handles events properly.
- Variables and parameters belonging to nested systems are now printed in latex with full path.

## 1.1.0

- Added `model_report()` to generate reports with model's equations, variables and parameters in LaTeX.
- Added support for stochastic simulations with rebop in reactions.
- Fix: `RateLaw` now use their parents reactant when copied if available.
- Update symbolite dependency 1 to 1.1.0.

## 1.0.0

- Major changes for release 1.0.0.

## 0.6.3

- Fix `Simulator.interact` when default values are negative (@tdinapoli).

## 0.6.2

- Add upper bound for `symbolite<0.7`.

## 0.6.1

- Update to `scipy-events >= 0.3.1`.

## 0.6.0

- Add event handling to `Simulator` using `scipy-events`.
- Change `System.variables` and `System.parameters` from `DataFrame` to `Series`.

## 0.5.0

- Update to `symbolite >= 0.6` to support serialization (pickle) of `System`.
- Add `__getnewargs__` to `Variable` and `Derivative` to support serialization
  of "locally-defined" `System`s with `cloudpickle`.

## 0.4.0

- `System.variables` and `System.paramters` return a `pandas.DataFrame` instead of a `Table` object.

## 0.3.1

- Add `__signature__` to `System`, for environments that do not support `dataclass_transform`.

## 0.3.0

- Rename `times` to `save_at` in `Simulator.interact`.
- Fix typing in `Simulator.solve` to accept `ArrayLike`.
- Improve `__repr__` for `System` type to show the number of components.
- Change `Backend` from `Enum` to `Literal`. No need to import the enum from `.compile`.

## 0.2.0

- Allow different ODE solvers and implement wrappers for SciPy and numbalsoda.
- Rename `Time` to `Independent` and `times` to `save_at` in `Simulator.solve`.
  Allows custom names for the independent variable
  and adding more then one independent variable in the future.
- Allow Sequence of variables in `Simulator.transform`.
- Several improvements to `Simulator.interact`.
- Add `ipywidgets` to extra requirements.
- Several improvements in typing and error messages.
- Prevent subclassing concrete systems (for now).

## 0.1.0

- First release of Poincaré.
