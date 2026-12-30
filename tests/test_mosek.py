import os
import sys
import types
import unittest
from unittest import mock

# Address of a MOSEK OptServer, such as http://solve.mosek.com:30080. The tests
# then solve the problems there, so they need the mosek package, but no license.
SERVER = os.environ.get("KVXOPT_TEST_MOSEK_SERVER")

class TestMOSEK(unittest.TestCase):

    def setUp(self):
        try:
            from kvxopt import msk
        except ImportError:
            if SERVER: raise
            self.skipTest("MOSEK not available")
        self.options = {}
        if SERVER:
            self.options[msk.mosek.sparam.remote_optserver_host] = SERVER
        patcher = mock.patch.object(msk, "options", dict(self.options))
        patcher.start()
        self.addCleanup(patcher.stop)

    def assertAlmostEqualLists(self,L1,L2,places=3):
        self.assertEqual(len(L1),len(L2))
        for u,v in zip(L1,L2): self.assertAlmostEqual(u,v,places)

    def test_conelp(self):
        from kvxopt import matrix, msk, solvers
        c = matrix([-6., -4., -5.])
        G = matrix([[ 16., 7.,  24.,  -8.,   8.,  -1.,  0., -1.,  0.,  0.,   7.,  -5.,   1.,  -5.,   1.,  -7.,   1.,   -7.,  -4.],
                    [-14., 2.,   7., -13., -18.,   3.,  0.,  0., -1.,  0.,   3.,   13.,  -6.,  13.,  12., -10.,  -6.,  -10., -28.],
                    [  5., 0., -15.,  12.,  -6.,  17.,  0.,  0.,  0., -1.,   9.,    6.,  -6.,   6.,  -7.,  -7.,  -6.,   -7., -11.]])
        h = matrix( [ -3., 5.,  12.,  -2., -14., -13., 10.,  0.,  0.,  0.,  68.,  -30., -19., -30.,  99.,  23., -19.,   23.,  10.] )
        dims = {'l': 2, 'q': [4, 4], 's': [3]}
        self.assertAlmostEqualLists(list(solvers.conelp(c, G, h, dims)['x']),list(msk.conelp(c, G, h, dims)[1]))

    def test_conelp_lower_triangle(self):
        from kvxopt import matrix, msk, solvers
        # minimize x  subject to  [x 1 0; 1 x 2; 0 2 x] >= 0
        # Only the lower triangle is defined, by columns.
        c = matrix([1.])
        G = matrix([-1., 0., 0.,  5., -1., 0.,  6., 7., -1.])
        h = matrix([0., 1., 0.,  -8., 0., 2.,  9., 3., 0.])
        dims = {'l': 0, 'q': [], 's': [3]}
        sol = solvers.conelp(c, G, h, dims)
        status, x, z = msk.conelp(c, G, h, dims)
        self.assertIs(status, msk.mosek.solsta.optimal)
        self.assertAlmostEqual(x[0], 5.0**0.5, 3)
        self.assertAlmostEqual(sol['x'][0], x[0], 3)
        # z is returned with both triangles
        for i in range(3):
            for j in range(i + 1):
                self.assertAlmostEqual(sol['z'][i + 3*j], z[i + 3*j], 3)
                self.assertAlmostEqual(z[i + 3*j], z[j + 3*i], 6)

    def test_lp(self):
        from kvxopt import matrix, msk, solvers
        c = matrix([-4., -5.])
        G = matrix([[2., 1., -1., 0.], [1., 2., 0., -1.]])
        h = matrix([3., 3., 0., 0.])
        self.assertAlmostEqualLists(list(solvers.lp(c, G, h)['x']),list(msk.lp(c, G, h)[1]))

    def test_lp_bounds(self):
        from kvxopt import matrix, solvers
        inf = float('inf')
        c = matrix([-1., 1., 2.])
        G = matrix([[1.], [1.], [0.]])
        lb, ub = matrix([-inf, 1., -1.]), matrix([2., inf, 5.])
        sol = solvers.lp(c, G, matrix([10.]), lb = lb, ub = ub, solver = 'mosek')
        self.assertEqual(sol['status'], 'optimal')
        self.assertAlmostEqualLists(list(sol['x']), [2., 1., -1.])
        self.assertAlmostEqualLists(list(sol['z']), [0.])
        self.assertAlmostEqualLists(list(sol['zlb']), [0., 1., 2.])
        self.assertAlmostEqualLists(list(sol['zub']), [1., 0., 0.])

    def test_lp_equality(self):
        from kvxopt import matrix, msk, solvers
        c = matrix([1., 2., 4.])
        G = matrix([[-1., 0., 0.], [0., -1., 0.], [0., 0., -1.]])
        h = matrix([0., 0., 0.])
        A = matrix([[1.], [1.], [1.]])
        b = matrix([1.])
        sol = solvers.lp(c, G, h, A, b)
        status, x, z, y = msk.lp(c, G, h, A, b)
        self.assertIs(status, msk.mosek.solsta.optimal)
        self.assertAlmostEqualLists(list(sol['x']), list(x))
        self.assertAlmostEqualLists(list(sol['z']), list(z))
        self.assertAlmostEqualLists(list(sol['y']), list(y))

    def test_lp_infeasible(self):
        from kvxopt import matrix, msk, solvers
        # x <= -1 and x >= 1
        c, G, h = matrix([1.]), matrix([1., -1.]), matrix([-1., -1.])
        self.assertIs(msk.lp(c, G, h)[0], msk.mosek.solsta.prim_infeas_cer)
        self.assertEqual(solvers.lp(c, G, h, solver='mosek')['status'],
                         'primal infeasible')

    def test_ilp(self):
        from kvxopt import matrix, msk
        # the relaxation has the solution (1.2, 1.2)
        c = matrix([-1., -1.])
        G = matrix([[2., 1., -1., 0.], [1., 2., 0., -1.]])
        h = matrix([3.6, 3.6, 0., 0.])
        status, x = msk.ilp(c, G, h, I={0, 1})
        self.assertIs(status, msk.mosek.solsta.integer_optimal)
        self.assertAlmostEqualLists([1., 1.], list(x))
        status, x = msk.ilp(c, G, h, I=set())
        self.assertIs(status, msk.mosek.solsta.optimal)
        self.assertAlmostEqualLists([1.2, 1.2], list(x))

    def test_qp(self):
        from kvxopt import matrix, msk, solvers
        P = matrix([[2., .5], [.5, 1.]])
        q = matrix([1., 1.])
        G = matrix([[-1., 0.], [0., -1.]])
        h = matrix([0., 0.])
        A = matrix([1., 1.], (1, 2))
        b = matrix(1.)
        sol = solvers.qp(P, q, G, h, A, b)
        status, x, z, y = msk.qp(P, q, G, h, A, b)
        self.assertIs(status, msk.mosek.solsta.optimal)
        self.assertAlmostEqualLists(list(sol['x']), list(x))
        self.assertAlmostEqualLists(list(sol['z']), list(z))
        self.assertAlmostEqualLists(list(sol['y']), list(y))

    def test_socp(self):
        from kvxopt import matrix, msk, solvers
        c = matrix([-2., 1., 5.])
        G = [ matrix( [[12., 13., 12.], [6., -3., -12.], [-5., -5., 6.]] ) ]
        G += [ matrix( [[3., 3., -1., 1.], [-6., -6., -9., 19.], [10., -2., -2., -3.]] ) ]
        h = [ matrix( [-12., -3., -2.] ),  matrix( [27., 0., 3., -42.] ) ]
        self.assertAlmostEqualLists(list(solvers.socp(c, Gq = G, hq = h)['x']),list(msk.socp(c, Gq = G, hq = h)[1]))

    def test_options(self):
        from kvxopt import matrix, msk, solvers
        msk.options = {**self.options, msk.mosek.iparam.log: 0}
        c = matrix([-4., -5.])
        G = matrix([[2., 1., -1., 0.], [1., 2., 0., -1.]])
        h = matrix([3., 3., 0., 0.])
        msk.lp(c, G, h)
        msk.lp(c, G, h, options={**self.options, msk.mosek.iparam.log: 1})
        status, x = msk.lp(c, G, h, options={**self.options, 'MSK_IPAR_LOG': 0})[:2]
        self.assertIs(status, msk.mosek.solsta.optimal)
        self.assertAlmostEqualLists([1., 1.], list(x))
        solvers.lp(c, G, h, solver='mosek', options={'mosek':{**self.options, msk.mosek.iparam.log: 1}})

    def test_parameter_names(self):
        # Does not need a license.
        from kvxopt import msk
        mosek = msk.mosek
        with mosek.Env() as env, env.Task(0, 0) as task:
            msk._set_options(task, {
                mosek.iparam.log: 3,
                mosek.dparam.optimizer_max_time: 10.0,
                'MSK_IPAR_INTPNT_MAX_ITERATIONS': 7,
                'MSK_IPAR_PRESOLVE_USE': 'MSK_PRESOLVE_MODE_OFF',
                'MSK_DPAR_INTPNT_TOL_PFEAS': 1e-6,
                'MSK_SPAR_DATA_FILE_NAME': 'name'})
            self.assertEqual(task.getintparam(mosek.iparam.log), 3)
            self.assertEqual(
                task.getdouparam(mosek.dparam.optimizer_max_time), 10.0)
            self.assertEqual(
                task.getintparam(mosek.iparam.intpnt_max_iterations), 7)
            self.assertEqual(task.getintparam(mosek.iparam.presolve_use),
                mosek.presolvemode.off)
            self.assertEqual(
                task.getdouparam(mosek.dparam.intpnt_tol_pfeas), 1e-6)
            self.assertEqual(
                task.getstrparam(mosek.sparam.data_file_name)[-1], 'name')
            for options in ({'log': 0}, {'MSK_SPAR_DATA_FILE_NAME': 1}):
                with self.assertRaises(ValueError):
                    msk._set_options(task, options)


class TestMOSEK9(unittest.TestCase):
    """ Runs without MOSEK, with replacements for mosek and kvxopt.msk. """

    def test_socp_without_near_optimal(self):
        import kvxopt
        from kvxopt import matrix, solvers
        # solsta.near_optimal was removed in MOSEK 9
        solsta = types.SimpleNamespace(optimal='optimal',
            prim_infeas_cer='prim_infeas_cer', dual_infeas_cer='dual_infeas_cer')
        mosek = types.ModuleType('mosek')
        mosek.solsta = solsta
        msk = types.ModuleType('kvxopt.msk')
        # minimize x  subject to  |x| <= 1
        c, Gq, hq = matrix(1.0), [matrix([0., -1.])], [matrix([1., 0.])]
        x, zq = matrix(-1.0), [matrix([1., 1.])]
        result = [solsta.optimal]
        msk.socp = lambda *args, **kwargs: (result[0], +x, matrix(0.0, (0, 1)),
                                            [+zq[0]])
        with mock.patch.dict(sys.modules, {'mosek': mosek, 'kvxopt.msk': msk}), \
                mock.patch.object(kvxopt, 'msk', msk, create=True):
            sol = solvers.socp(c, Gq=Gq, hq=hq, solver='mosek')
            self.assertEqual(sol['status'], 'optimal')
            self.assertAlmostEqual(sol['primal objective'], -1.0)
            self.assertAlmostEqual(sol['gap'], 0.0)
            result[0] = 'unknown'
            sol = solvers.socp(c, Gq=Gq, hq=hq, solver='mosek')
            self.assertEqual(sol['status'], 'unknown')

if __name__ == '__main__':
    unittest.main()
