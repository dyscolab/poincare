import sys

import numpy as np

from ..compile import get_equations
from ..simulator import Simulator
from ..types import EquationGroup, System, Variable, initial
from .utils import is_same_variable


def test_first_order_equation():
    class Model(System):
        x: Variable = initial(default=0)
        y: Variable = initial(default=0)
        reaction = EquationGroup(
            x.derive() << x,
        )

    for m in [Model, Model()]:
        m: Model
        assert is_same_variable(m.x, m.reaction.equations[0].lhs.variable)
        equations = get_equations(m)
        assert len(equations) == 1
        assert equations[m.x.derive()] == [m.reaction.equations[0].rhs]


def test_many_equations_for_the_same_variable():
    """The sum of the equations is nested deeper than the recursion limit."""
    n = sys.getrecursionlimit() + 100

    namespace = System.__prepare__("Model", (System,))
    namespace["x"] = x = Variable(initial=1)
    namespace["__annotations__"] = {"x": Variable}
    for i in range(n):
        namespace[f"reaction_{i}"] = EquationGroup(x.derive() << -x)
    Model = type("Model", (System,), namespace)

    problem = Simulator(Model).create_problem()
    dy = problem.rhs(0.0, problem.y, problem.p, np.empty_like(problem.y))
    assert dy == [-n]
