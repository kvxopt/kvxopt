import math
import unittest

from kvxopt import blas, exp, log, matrix, solvers, sparse, spmatrix

QUIET = {'show_progress': False}
TOL = 1e-7


class TestInfeasibleQP(unittest.TestCase):

    def check_primal_certificate(self, sol, G, h, A=None, b=None):
        self.assertEqual(sol['status'], 'primal infeasible')
        self.assertIsNone(sol['x'])
        self.assertIsNone(sol['s'])
        z, y = matrix(sol['z']), sol['y']
        r, hz = G.T * z, blas.dot(h, z)
        if A is not None:
            r += A.T * y
            hz += blas.dot(b, y)
        self.assertGreaterEqual(min(z), 0.0)
        self.assertAlmostEqual(hz, -1.0, 6)
        self.assertLessEqual(blas.nrm2(r), TOL)
        self.assertLessEqual(
            sol['residual as primal infeasibility certificate'], TOL)
        self.assertEqual(sol['dual objective'], 1.0)

    def test_overflowing_iterates(self):
        # x >= 1 and x <= 0: "domain error" in CVXOPT (issues 202 and 229).
        G, h = matrix([1.0, -1.0]), matrix([0.0, -1.0])
        for kktsolver in (None, 'ldl', 'ldl2', 'chol', 'chol2'):
            with self.subTest(kktsolver=kktsolver):
                sol = solvers.qp(matrix(1.0), matrix(0.0), G, h,
                    kktsolver=kktsolver, options=QUIET)
                self.check_primal_certificate(sol, G, h)

    def test_sparse_and_equalities(self):
        # x >= 0, x1 + x2 = -1
        I = spmatrix(1.0, range(2), range(2))
        G, h = -I, matrix(0.0, (2, 1))
        A, b = matrix(1.0, (1, 2)), matrix(-1.0)
        sol = solvers.qp(I, matrix(1.0, (2, 1)), G, h, A, b, options=QUIET)
        self.check_primal_certificate(sol, G, h, A, b)

    def test_maxiters(self):
        # The iterates diverge without an overflow.
        I = spmatrix(1.0, range(2), range(2))
        G, h = sparse([I, -I]), matrix([-1.0, 1.0, -1.0, 1.0])
        sol = solvers.qp(I, matrix(1.0, (2, 1)), G, h, options=QUIET)
        self.check_primal_certificate(sol, G, h)

    def test_second_order_and_semidefinite_cones(self):
        # x >= 1 and x*I <= 0 (order 2), with the cone |0| <= 1.
        G = matrix([-1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
        h = matrix([-1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        dims = {'l': 1, 'q': [2], 's': [2]}
        sol = solvers.coneqp(matrix(1.0), matrix(0.0), G, h, dims,
            options=QUIET)
        self.assertEqual(sol['status'], 'primal infeasible')
        self.assertLessEqual(blas.nrm2(G.T * sol['z']), TOL)
        self.assertAlmostEqual(blas.dot(h, sol['z']), -1.0, 6)
        self.assertGreaterEqual(sol['dual slack'], 0.0)

    def test_unbounded(self):
        # minimize x1^2 / 2 - x2 subject to x2 >= 0
        P = matrix([[1.0, 0.0], [0.0, 0.0]])
        q, G = matrix([0.0, -1.0]), matrix([[0.0], [-1.0]])
        sol = solvers.qp(P, q, G, matrix(0.0), options=QUIET)
        self.assertEqual(sol['status'], 'dual infeasible')
        x, s = sol['x'], sol['s']
        self.assertAlmostEqual(blas.dot(q, x), -1.0, 6)
        self.assertLessEqual(blas.nrm2(P * x), TOL)
        self.assertLessEqual(blas.nrm2(G * x + s), TOL)
        self.assertGreaterEqual(min(s), 0.0)
        self.assertIsNone(sol['y'])
        self.assertIsNone(sol['z'])

    def test_feasible_is_never_infeasible(self):
        # Stop at every iteration of a feasible problem.
        P = matrix([[2.0, 0.5], [0.5, 1.0]])
        q, G = matrix([1.0, 1e6]), matrix([[-1.0, 0.0], [0.0, -1.0]])
        h, A, b = matrix(0.0, (2, 1)), matrix(1.0, (1, 2)), matrix(1.0)
        n = solvers.qp(P, q, G, h, A, b, options=QUIET)['iterations']
        for k in range(1, n):
            sol = solvers.qp(P, q, G, h, A, b,
                options=dict(QUIET, maxiters=k))
            self.assertEqual(sol['status'], 'unknown')
            self.assertEqual(sol['iterations'], k)
            self.assertIsNotNone(sol['x'])

    def test_small_coefficients(self):
        # Bounded and feasible problems with solutions of order 1e8, stopped
        # at x = s = z = 1 or close to it.
        one = matrix(1.0)
        start = {'x': one, 's': one, 'z': one}
        for P, q, G, h in ((1e-8, -1.0, -1.0, 0.0),
                           (0.0, -1.0, 1e-8, 1.0),
                           (1.0, 0.0, -1e-8, -1.0)):
            for k in (1, 2, 3):
                with self.subTest(P=P, q=q, G=G, h=h, maxiters=k):
                    sol = solvers.coneqp(matrix(P), matrix(q), matrix(G),
                        matrix(h), initvals=start,
                        options=dict(QUIET, maxiters=k))
                    self.assertNotIn('infeasible', sol['status'])

    def test_slack_residual_does_not_hide_curvature(self):
        one = matrix(1.0)
        sol = solvers.coneqp(matrix(1e-8), matrix(-1.0), matrix(-1.0),
            matrix(0.0), options=dict(QUIET, maxiters=1),
            initvals={'x': one, 's': matrix(1.0 + 1e-7), 'z': one})
        self.assertEqual(sol['status'], 'unknown')
        # Positive definite P, x = 0 is strictly feasible, default start.
        P = spmatrix([4.315762372617799e-6, 5.804495448173646e-10,
            2.1777346707471124e-12], range(3), range(3))
        q = matrix([0.19254060583859198, -0.40080812103195607,
            -1.9029547557688855])
        G = matrix([-1.0899948755544535, 1.0368790788896665,
            0.24890272766509133, 0.39476963461375775,
            0.18532666042839877, -1.6660625253119432], (2, 3))
        h = matrix([0.8552509687647372, 0.5063848458947204])
        sol = solvers.qp(P, q, G, h, options=QUIET)
        self.assertNotIn('infeasible', sol['status'])

    def test_certificate_with_large_q(self):
        # G'*z is lost in the rounding error of P*x + q + G'*z.
        G, h = matrix([1.0, -1.0]), matrix([0.0, -1.0])
        sol = solvers.qp(matrix(1.0), matrix(1e20), G, h,
            options=dict(QUIET, maxiters=30),
            initvals={'x': matrix(0.0), 's': matrix(1.0, (2, 1)),
                'z': matrix([2.0, 1.0])})
        self.check_primal_certificate(sol, G, h)

    def test_certificate_after_bad_candidate(self):
        # z is orthogonal to G at the start, but h'*z is lost in rounding.
        G = matrix([[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]])
        h = matrix([1.0, 0.0, 0.0, -1.0])
        M = 1e12
        sol = solvers.qp(matrix([[1.0, 0.0], [0.0, 1.0]]),
            matrix(0.0, (2, 1)), G, h, options=QUIET,
            initvals={'x': matrix(0.0, (2, 1)), 's': matrix(1.0, (4, 1)),
                'z': matrix([M, M, M + 1, M + 1])})
        self.check_primal_certificate(sol, G, h)

    def test_large_scale_start(self):
        # 1.0 is lost in the rounding error of the initial slacks.
        I = spmatrix(1.0, range(2), range(2))
        sol = solvers.qp(I, matrix(1.0, (2, 1)), sparse([I, -I]),
            matrix(1e20, (4, 1)), options=QUIET)
        self.assertEqual(sol['status'], 'optimal')
        self.assertAlmostEqual(sol['x'][0], -1.0, 5)

    def test_data_not_finite(self):
        G, h = matrix([1.0, -1.0]), matrix(1.0, (2, 1))
        for bad in (float('nan'), float('inf')):
            with self.assertRaisesRegex(ValueError, "finite"):
                solvers.qp(matrix(1.0), matrix(bad), G, h, options=QUIET)


class TestSingularGP(unittest.TestCase):

    # minimize x*y subject to x*y >= 12 (CVXOPT issue 36)
    K = [1, 1]
    F = matrix([[1.0, -1.0], [1.0, -1.0]])
    g = log(matrix([1.0, 12.0]))

    def test_default(self):
        sol = solvers.gp(self.K, self.F, self.g, options=QUIET)
        self.assertEqual(sol['status'], 'optimal')
        self.assertAlmostEqual(math.exp(sol['primal objective']), 12.0, 4)
        x = exp(sol['x'])
        self.assertAlmostEqual(x[0] * x[1], 12.0, 4)

    def test_options_are_not_modified(self):
        options = dict(QUIET)
        solvers.gp(self.K, self.F, self.g, options=options)
        self.assertEqual(options, QUIET)

    def test_disabled(self):
        for kwargs in ({'options': dict(QUIET, kktreg=0.0)},
                       {'options': QUIET, 'kktsolver': 'chol2'}):
            with self.assertRaisesRegex(ValueError, "Rank"):
                solvers.gp(self.K, self.F, self.g, **kwargs)

    def test_unsolvable_keeps_error(self):
        # minimize x*y without constraints
        with self.assertRaisesRegex(ValueError, "Rank"):
            solvers.gp([1], self.F[0, :], self.g[:1], options=QUIET)

    def test_kktsolver_names(self):
        F, g = matrix([1.0, -1.0]), matrix(0.0, (2, 1))
        for kktsolver in ('ldl', 'ldl2', 'chol', 'chol2'):
            with self.subTest(kktsolver=kktsolver):
                sol = solvers.gp([2], F, g, kktsolver=kktsolver,
                    options=QUIET)
                self.assertEqual(sol['status'], 'optimal')
                self.assertAlmostEqual(sol['x'][0], 0.0, 5)
        with self.assertRaisesRegex(ValueError, "kktsolver"):
            solvers.gp([2], F, g, kktsolver='none', options=QUIET)


class TestSolveTime(unittest.TestCase):

    def test_all_solvers(self):
        one = matrix(1.0)
        G, h = matrix([1.0, -1.0]), matrix(1.0, (2, 1))

        def F(x=None, z=None):
            if x is None: return 0, matrix(0.0)
            f, Df = x**2, 2 * x.T
            return (f, Df) if z is None else (f, Df, 2 * z[0] * one)

        def Fl(x=None, z=None):
            if x is None: return 1, matrix(0.0)
            f, Df = x**2 - 1.0, 2 * x.T
            return (f, Df) if z is None else (f, Df, 2 * z[0] * one)

        calls = {
            'conelp': lambda: solvers.conelp(one, G, h, options=QUIET),
            'coneqp': lambda: solvers.coneqp(one, one, G, h, options=QUIET),
            'coneqp without inequalities':
                lambda: solvers.coneqp(one, one, options=QUIET),
            'lp': lambda: solvers.lp(one, G, h, options=QUIET),
            'socp': lambda: solvers.socp(one, G, h, options=QUIET),
            'sdp': lambda: solvers.sdp(one, G, h, options=QUIET),
            'qp': lambda: solvers.qp(one, one, G, h, options=QUIET),
            'cp': lambda: solvers.cp(F, G, h, options=QUIET),
            'cpl': lambda: solvers.cpl(one, Fl, options=QUIET),
            'gp': lambda: solvers.gp([1], one, one, G, h, options=QUIET),
        }
        for name, call in calls.items():
            with self.subTest(solver=name):
                sol = call()
                self.assertEqual(sol['status'], 'optimal')
                self.assertIsInstance(sol['solve time'], float)
                self.assertGreater(sol['solve time'], 0.0)
                self.assertIsInstance(sol['iterations'], int)

    def test_external_solver(self):
        try:
            from kvxopt import glpk  # noqa: F401
        except ImportError:
            self.skipTest("GLPK not available")
        sol = solvers.lp(matrix(1.0), matrix([1.0, -1.0]),
            matrix(1.0, (2, 1)), solver='glpk',
            options={'glpk': {'msg_lev': 'GLP_MSG_OFF'}})
        self.assertGreater(sol['solve time'], 0.0)

    def test_signature_is_kept(self):
        import inspect
        self.assertEqual(list(inspect.signature(solvers.qp).parameters)[:4],
            ['P', 'q', 'G', 'h'])


if __name__ == '__main__':
    unittest.main()
