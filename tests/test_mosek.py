import sys
import types
import unittest
from unittest import mock

class TestMOSEK(unittest.TestCase):

    def setUp(self):
        try:
            from kvxopt import msk
        except:
            self.skipTest("MOSEK not available")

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

    def test_lp(self):
        from kvxopt import matrix, msk, solvers
        c = matrix([-4., -5.])
        G = matrix([[2., 1., -1., 0.], [1., 2., 0., -1.]])
        h = matrix([3., 3., 0., 0.])
        self.assertAlmostEqualLists(list(solvers.lp(c, G, h)['x']),list(msk.lp(c, G, h)[1]))

    # TODO: test msk.qp() and msk.ilp()
    #def test_ilp(self):
    #    msk.ilp()
    #
    #def test_qp(self):
    #    msk.qp()

    def test_socp(self):
        from kvxopt import matrix, msk, solvers
        c = matrix([-2., 1., 5.])
        G = [ matrix( [[12., 13., 12.], [6., -3., -12.], [-5., -5., 6.]] ) ]
        G += [ matrix( [[3., 3., -1., 1.], [-6., -6., -9., 19.], [10., -2., -2., -3.]] ) ]
        h = [ matrix( [-12., -3., -2.] ),  matrix( [27., 0., 3., -42.] ) ]
        self.assertAlmostEqualLists(list(solvers.socp(c, Gq = G, hq = h)['x']),list(msk.socp(c, Gq = G, hq = h)[1]))

    def test_options(self):
        from kvxopt import matrix, msk, solvers
        msk.options = {msk.mosek.iparam.log: 0}
        c = matrix([-4., -5.])
        G = matrix([[2., 1., -1., 0.], [1., 2., 0., -1.]])
        h = matrix([3., 3., 0., 0.])
        msk.lp(c, G, h)
        msk.lp(c, G, h, options={msk.mosek.iparam.log: 1})
        solvers.lp(c, G, h, solver='mosek', options={'mosek':{msk.mosek.iparam.log: 1}})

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
