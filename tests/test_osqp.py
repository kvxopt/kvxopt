import unittest

class TestOSQP(unittest.TestCase):

    def setUp(self):
        try:
            from kvxopt import osqp, matrix, sparse
            c = matrix([-4., -5.])
            G = sparse(matrix([[2., 1., -1., 0.], [1., 2., 0., -1.]]))
            h = matrix([3., 3., 0., 0.])
            A = sparse(matrix([1.0,1.0],(1,2)))
            b = matrix(1.0)
            self._prob_data = (c,G,h,A,b)
            self.opts = {'verbose': 0,
                         'eps_abs': 1.0e-09,
                         'eps_rel': 1.0e-09,
                         'max_iter': 2500,
                         'rho': 0.1,
                         'adaptive_rho': False,
                         'polish': False,
                         'check_termination': 1,
                         'warm_start': True}

        except ImportError:
            self.skipTest("OSQP not available")

    def assertAlmostEqualLists(self,L1,L2,places=7, msg=None):
        self.assertEqual(len(L1),len(L2))
        for u,v in zip(L1,L2): self.assertAlmostEqual(u,v,places, msg=msg)



    def test_lp(self):
        from kvxopt import solvers, osqp
        c,G,h,A,b = self._prob_data
        sol1 = solvers.lp(c,G,h)
        self.assertTrue(sol1['status']=='optimal')
        sol2 = solvers.lp(c,G,h, solver='osqp', options={'osqp': self.opts})
        self.assertTrue(sol2['status']=='optimal')

        self.assertAlmostEqualLists(list(sol1['x']), list(sol2['x']), 2)
        self.assertAlmostEqualLists(list(sol1['z']), list(sol2['z']), 2)
        self.assertAlmostEqualLists(list(sol1['y']), list(sol2['y']), 2)

        sol3 = solvers.lp(c,G,h,A,b)
        self.assertTrue(sol3['status']=='optimal')
        sol4 = solvers.lp(c,G,h,A,b,solver='osqp', options={'osqp': self.opts})
        self.assertTrue(sol4['status']=='optimal')
        self.assertAlmostEqualLists(list(sol3['x']), list(sol4['x']), 2)
        self.assertAlmostEqualLists(list(sol3['z']), list(sol4['z']), 2)
        self.assertAlmostEqualLists(list(sol3['y']), list(sol4['y']), 2)

        sol5 = osqp.qp(c,G,h, options=self.opts)
        self.assertTrue(sol5[0]=='solved')
        sol6 = osqp.qp(c,G,h,A,b, options=self.opts)
        self.assertTrue(sol6[0]=='solved')
        sol7 = osqp.qp(c,G,h,None,None, options=self.opts)
        self.assertTrue(sol7[0]=='solved')


    def test_qp(self):

        from kvxopt import solvers, osqp, spmatrix, sparse, matrix
        # Example from OSQP
        q = matrix([1., 1.])
        P = sparse(matrix([[4, 1], [1, 2]]))
        G = sparse(matrix([[1., 1, 0, -1, -1,  0],
                           [1., 0, 1, -1,  0, -1]]))
        h = matrix([1, 0.7, 0.7, -1, 0, 0])

        x = [0.3, 0.7]
        y = []
        z = [0, 0, 0.2, 2.9, 0, 0]
        obj = 1.88

        sol1 = solvers.qp(P, q, G, h, solver = 'osqp', options={'osqp': self.opts})
        self.assertTrue(sol1['status']=='optimal')

        self.assertAlmostEqualLists(list(sol1['x']), x, 2)
        self.assertAlmostEqualLists(list(sol1['y']), y, 2)
        self.assertAlmostEqualLists(list(sol1['z']), z, 1)
        self.assertAlmostEqual(sol1['primal objective'], obj, 5)

    def test_qp2(self):

        from kvxopt import solvers, osqp, spmatrix, sparse, matrix
        # Example from OSQP
        q = matrix([1., 1.])
        P = 2*sparse(matrix([[2, 0.5], [0.5, 1]]))
        G = sparse(matrix([[-1,  0], [0, -1]]))
        h = matrix([0, 0], tc='d')
        A = sparse([1, 1]).T
        b =  matrix(1.0)

        x = [0.25, 0.75]
        y = [-2.75]
        z = [0, 0]
        obj = 1.875

        sol1 = solvers.qp(P, q, G, h, A, b, solver='osqp', options=self.opts)
        self.assertTrue(sol1['status'] == 'optimal')

        self.assertAlmostEqualLists(list(sol1['x']), x, 2)
        self.assertAlmostEqualLists(list(sol1['y']), y, 2)
        self.assertAlmostEqualLists(list(sol1['z']), z, 1)
        self.assertAlmostEqual(sol1['primal objective'], obj, 3)


    # Test taken from:
    # https://github.com/oxfordcontrol/osqp-python/blob/master/module/tests/basic_test.py
    def test_basic_OSQP_format(self):
        from kvxopt import solvers, osqp, spmatrix, sparse, matrix, spdiag

        P = spdiag([11.0, 0])
        q = matrix([3.0, 4.0])
        A = sparse([[-1, 0], [0, -1], [-1, -3], [2, 5], [3, 4]]).T
        u = matrix([0., 0., -15, 100, 80])
        l = -1e06 * matrix(1.0, u.size)
        x = [0, 5]
        y = [1.66666667, 0., 1.33333333, 0., 0.]


        (res, x1, y1) = osqp.solve(q, A, l, u, P, options=self.opts)
        self.assertTrue(res =='solved')
        self.assertAlmostEqualLists(list(x1), x, 2)
        self.assertAlmostEqualLists(list(y1), y, 2)

    def test_osqp_direct_call(self):
        """Test calling osqp.qp directly (regression test for memory issues)"""
        from kvxopt import osqp, matrix, sparse
        
        # Simple LP problem
        c = matrix([-4., -5.])
        G = sparse(matrix([[2., 1., -1., 0.], [1., 2., 0., -1.]]))
        h = matrix([3., 3., 0., 0.])
        
        # Call osqp.qp directly
        result = osqp.qp(c, G, h, options=self.opts)
        
        # Check that it doesn't segfault and returns valid results
        self.assertEqual(len(result), 4)  # (status, x, z, y)
        self.assertEqual(result[0], 'solved')
        self.assertEqual(len(result[1]), 2)  # x vector
        self.assertEqual(len(result[2]), 4)  # z vector
        self.assertEqual(len(result[3]), 0)  # y vector (no equality constraints)

    def test_osqp_via_solvers_lp(self):
        """Test OSQP through solvers.lp interface (regression test)"""
        from kvxopt import solvers, matrix, sparse
        
        # Simple LP problem
        c = matrix([-4., -5.])
        G = sparse(matrix([[2., 1., -1., 0.], [1., 2., 0., -1.]]))
        h = matrix([3., 3., 0., 0.])
        
        # Call through solvers.lp
        sol = solvers.lp(c, G, h, solver='osqp', options={'osqp': self.opts})
        
        # Check that it doesn't segfault and returns valid results
        self.assertEqual(sol['status'], 'optimal')
        self.assertIsNotNone(sol['x'])
        self.assertEqual(len(sol['x']), 2)

    def test_qp_lower_triangle(self):
        """Only the lower triangular part of P is referenced by solvers.qp"""
        from kvxopt import solvers, matrix, sparse

        full = matrix([[2., 1.], [1., 2.]])
        lower = matrix([[2., 1.], [0., 2.]])
        q = matrix([-3., 1.])
        G = matrix([[1., -1., 0., 0.], [0., 0., 1., -1.]])
        h = matrix(5., (4, 1))
        for P in (full, lower, sparse(full), sparse(lower)):
            sol = solvers.qp(P, q, G, h, solver='osqp',
                             options={'osqp': self.opts})
            self.assertEqual(sol['status'], 'optimal')
            self.assertAlmostEqual(sol['x'][0], 7. / 3., 3)
            self.assertAlmostEqual(sol['x'][1], -5. / 3., 3)
            self.assertAlmostEqual(sol['primal objective'], -13. / 3., 3)


if __name__ == '__main__':
    unittest.main()
