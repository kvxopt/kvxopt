from kvxopt import matrix, solvers
from kvxopt.solvers import SolverResult

c = matrix([-4.0, -5.0])
G = matrix([[2.0, 1.0, -1.0, 0.0], [1.0, 2.0, 0.0, -1.0]])
h = matrix([3.0, 3.0, 0.0, 0.0])

lp_res = solvers.lp(c, G, h)
lp_bounds_res = solvers.lp(c, G, h, lb=0.0, ub=matrix([1.0, 1.0]))
lp_no_G_res = solvers.lp(c, lb=None, ub=1.0, A=matrix([[1.0], [1.0]]), b=matrix([1.0]))
lp_none_res = solvers.lp(c, None, None, lb=0.0)
qp_res = solvers.qp(matrix([[2.0, 0.0], [0.0, 2.0]]), c)

_: SolverResult = lp_res
_: SolverResult = qp_res
