import unittest
from kvxopt import matrix, normal, setseed, solvers, sparse, spmatrix, uniform

inf = float('inf')
OPTIONS = {'show_progress': False, 'glpk': {'msg_lev': 'GLP_MSG_OFF'},
    'osqp': {'verbose': False, 'eps_abs': 1e-6, 'eps_rel': 1e-6,
        'max_iter': 200000}}


def available():
    names = [None]
    for name in ('glpk', 'osqp'):
        try:
            __import__('kvxopt.' + name)
        except ImportError:
            continue
        names.append(name)
    return names


class TestLPBounds(unittest.TestCase):

    def lp(self, *args, **kwargs):
        return solvers.lp(*args, options = OPTIONS, **kwargs)

    def assertClose(self, a, b, tol = 1e-5):
        self.assertEqual(a.size, b.size)
        for x, y in zip(a, b):
            if x != y: self.assertLess(abs(x - y), tol)

    def setUp(self):
        # x = (2,1,-1) with multipliers of the three kinds of bounds
        self.c = matrix([-1.0, 1.0, 2.0])
        self.G = matrix([[1.0], [1.0], [0.0]])
        self.h = matrix([10.0])
        self.lb = matrix([-inf, 1.0, -1.0])
        self.ub = matrix([2.0, inf, 5.0])

    def check(self, sol, tol = 1e-5):
        self.assertEqual(sol['status'], 'optimal')
        self.assertClose(sol['x'], matrix([2.0, 1.0, -1.0]), tol)
        self.assertClose(sol['s'], matrix([7.0]), tol)
        self.assertClose(sol['z'], matrix([0.0]), tol)
        self.assertClose(sol['slb'], matrix([inf, 0.0, 0.0]), tol)
        self.assertClose(sol['sub'], matrix([0.0, inf, 6.0]), tol)
        self.assertClose(sol['zlb'], matrix([0.0, 1.0, 2.0]), tol)
        self.assertClose(sol['zub'], matrix([1.0, 0.0, 0.0]), tol)
        self.assertLess(abs(sol['primal objective'] + 3.0), tol)
        self.assertLess(abs(sol['dual objective'] + 3.0), tol)

    def test_solution(self):
        for solver in available():
            for G in (self.G, sparse(self.G)):
                with self.subTest(solver = solver, G = type(G)):
                    self.check(self.lp(self.c, G, self.h, lb = self.lb,
                        ub = self.ub, solver = solver), 1e-4)

    def test_arguments_not_modified(self):
        args = [self.c, self.G, self.h, self.lb, self.ub]
        copies = [+a for a in args]
        self.lp(*args[:3], lb = self.lb, ub = self.ub)
        for a, b in zip(args, copies):
            self.assertEqual(list(a), list(b))

    def test_no_bounds(self):
        G, h = matrix([-1.0, 1.0]), matrix([0.0, 1.0])
        sol = self.lp(matrix([1.0]), G, h)
        self.assertNotIn('zlb', sol)
        sol = self.lp(matrix([1.0]), G, h, lb = -inf, ub = inf)
        self.assertEqual(list(sol['zlb']) + list(sol['zub']), [0.0, 0.0])
        self.assertEqual(sol['s'].size, (2,1))

    def test_without_G(self):
        # minimize x1 + 2*x2, x1 + x2 = 1, 0 <= x <= 0.75
        c, A, b = matrix([1.0, 2.0]), matrix([[1.0], [1.0]]), matrix([1.0])
        for solver in available():
            with self.subTest(solver = solver):
                sol = self.lp(c, A = A, b = b, lb = 0, ub = 0.75,
                    solver = solver)
                self.assertEqual(sol['status'], 'optimal')
                self.assertClose(sol['x'], matrix([0.75, 0.25]), 1e-4)
                self.assertClose(sol['zub'], matrix([1.0, 0.0]), 1e-4)
                self.assertEqual(sol['z'].size, (0,1))

    def test_no_inequalities(self):
        c, b = matrix([1.0, 1.0]), matrix([2.0, 0.0])
        A = matrix([1.0, 1.0, 1.0, -1.0], (2,2))
        for solver in available():
            for kwargs in ({}, {'lb': -inf}):
                with self.subTest(solver = solver, kwargs = kwargs):
                    sol = self.lp(c, A = A, b = b, solver = solver, **kwargs)
                    self.assertEqual(sol['status'], 'optimal')
                    self.assertAlmostEqual(sol['primal objective'], 2.0, 4)
                    self.assertAlmostEqual(sol['y'][0], -1.0, 4)
                    self.assertEqual(sol['s'].size, (0,1))
                    self.assertEqual(sol['z'].size, (0,1))

    def test_random(self):
        # same result as with the bounds in G, for every solver, and
        # with some variables fixed by their bounds
        setseed(7)
        m, n, p = 8, 12, 3
        for k in range(5):
            x0, c, A, G = uniform(n), normal(n), normal(p,n), normal(m,n)
            h, b = G*x0 + 0.1, A*x0
            lb, ub = matrix(0.0, (n,1)), matrix(1.0, (n,1))
            lb[:2] = ub[:2] = x0[:2]
            I = matrix(0.0, (n,n)); I[::n+1] = 1.0
            Gx, hx = matrix([G, -I, I]), matrix([h, -lb, ub])
            for solver in available():
                with self.subTest(k = k, solver = solver):
                    ref = self.lp(c, Gx, hx, A, b, solver = solver)
                    sol = self.lp(c, G, h, A, b, lb = lb, ub = ub,
                        solver = solver)
                    self.assertEqual(sol['status'], ref['status'])
                    self.assertClose(sol['x'], ref['x'])
                    self.assertClose(matrix([sol['z'], sol['zlb'],
                        sol['zub']]), ref['z'])
                    # OSQP does not converge for all these problems
                    if solver == 'osqp': continue
                    self.assertEqual(sol['status'], 'optimal')
                    r = c + G.T*sol['z'] + A.T*sol['y'] - sol['zlb'] + \
                        sol['zub']
                    self.assertClose(r, matrix(0.0, (n,1)))

    def test_infeasible(self):
        for solver in (None, 'glpk', 'osqp'):
            if solver not in available(): continue
            sol = self.lp(self.c, self.G, self.h, lb = 1, ub = 0,
                solver = solver)
            self.assertEqual(sol['status'], 'primal infeasible')
            self.assertIsNone(sol['slb'])
            self.assertIsNone(sol['sub'])
            if solver != 'glpk':
                self.assertAlmostEqual(-self.h[0]*sol['z'][0] +
                    sum(sol['zlb']), 1.0, places = 5)
            else:
                self.assertIsNone(sol['zlb'])

    def test_unbounded(self):
        sol = self.lp(matrix([1.0, 0.0]), ub = 3)
        self.assertEqual(sol['status'], 'dual infeasible')
        self.assertIsNone(sol['zlb'])
        self.assertIsNone(sol['zub'])
        self.assertEqual(sol['slb'][0], inf)
        self.assertAlmostEqual(sol['sub'][0], -sol['x'][0], places = 5)

    def test_start(self):
        sol = self.lp(self.c, self.G, self.h, lb = self.lb, ub = self.ub)
        again = self.lp(self.c, self.G, self.h, lb = self.lb, ub = self.ub,
            primalstart = sol, dualstart = sol)
        self.check(again)
        self.assertLess(again['iterations'], sol['iterations'])
        # modeling.op.solve() uses the name 'default'
        for start in ({'primalstart': sol}, {'dualstart': sol}):
            self.check(self.lp(self.c, self.G, self.h, lb = self.lb,
                ub = self.ub, solver = 'default', **start))

    def test_invalid(self):
        def lp(**kwargs): return self.lp(self.c, self.G, self.h, **kwargs)
        for v in ('0', True, matrix([0.0, 0.0]), matrix([0, 0, 0]),
            spmatrix([], [], [], (3,1))):
            for name in ('lb', 'ub'):
                with self.assertRaises(TypeError): lp(**{name: v})
        nan = float('nan')
        for kwargs in ({'lb': nan}, {'ub': nan}, {'lb': inf}, {'ub': -inf},
            {'lb': matrix([0.0, inf, 0.0])}):
            with self.assertRaises(ValueError): lp(**kwargs)
        for args in ((self.G, None), (None, self.h)):
            with self.assertRaises(TypeError): self.lp(self.c, *args)


if __name__ == '__main__':
    unittest.main()
