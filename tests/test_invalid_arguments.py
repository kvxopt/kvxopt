"""
Invalid arguments must raise an exception instead of reading or writing out of
bounds. Most of these cases used to crash the interpreter, so a regression can
abort the whole test run.
"""
import sys
import unittest
import warnings

from kvxopt import (base, blas, klu, lapack, matrix, misc_solvers, solvers,
                    sparse, spmatrix, umfpack)


def diag(n, value=2.0, tc='d'):
    return spmatrix(value, range(n), range(n), (n, n), tc)


class TestSparseFactors(unittest.TestCase):

    def test_umfpack_dimensions(self):
        for tc in ('d', 'z'):
            big, small = diag(500, tc=tc), diag(2, tc=tc)
            for A, other in ((small, big), (big, small)):
                Fs = umfpack.symbolic(other)
                Fn = umfpack.numeric(other, Fs)
                b = matrix(1.0, (A.size[0], 1), tc)
                with self.assertRaises(ValueError):
                    umfpack.numeric(A, Fs)
                with self.assertRaises(ValueError):
                    umfpack.solve(A, Fn, b)
                with self.assertRaises(ValueError):
                    umfpack.get_numeric(A, Fn)
                self.assertEqual(list(b), [1.0] * A.size[0])

    def test_umfpack_rectangular(self):
        A = sparse(matrix([1.0, 0.0, 2.0, 0.0, 3.0, 1.0], (3, 2)))
        Fn = umfpack.numeric(A, umfpack.symbolic(A))
        L, U, P, Q, R = umfpack.get_numeric(A, Fn)
        for v in matrix(P * R * A * Q - L * U):
            self.assertAlmostEqual(v, 0.0)
        with self.assertRaises(ValueError):
            umfpack.get_numeric(A.T, Fn)

    def test_klu_dimensions(self):
        for tc in ('d', 'z'):
            big, small = diag(500, tc=tc), diag(2, tc=tc)
            for A, other in ((small, big), (big, small)):
                Fs = klu.symbolic(other)
                Fn = klu.numeric(other, Fs)
                b = matrix(1.0, (A.size[0], 1), tc)
                with self.assertRaises(ValueError):
                    klu.numeric(A, Fs)
                with self.assertRaises(ValueError):
                    klu.solve(A, Fs, Fn, b)
                with self.assertRaises(ValueError):
                    klu.get_numeric(A, Fs, Fn)
                with self.assertRaises(ValueError):
                    klu.get_det(A, Fs, Fn)
                # Symbolic and numeric factors of different matrices
                with self.assertRaises(ValueError):
                    klu.solve(A, klu.symbolic(A), Fn, b)

    def test_klu_pattern(self):
        n = 200
        dense = sparse(matrix(1.0, (n, n))) + diag(n, float(n))
        for tc in ('d', 'z'):
            Fs = klu.symbolic(diag(n, tc=tc))
            with self.assertRaises(ValueError):
                klu.numeric(dense * matrix(1.0, tc=tc), Fs)

        # Same number of entries, on the other side of the diagonal
        upper = spmatrix(1.0, [0, 1, 0], [0, 1, 1])
        lower = spmatrix(1.0, [0, 1, 1], [0, 1, 0])
        with self.assertRaises(ValueError):
            klu.numeric(lower, klu.symbolic(upper))

        # A missing entry outside of the diagonal blocks
        Fs = klu.symbolic(upper)
        with self.assertRaises(ValueError):
            klu.numeric(diag(2), Fs)

        # Other values with the same pattern are fine
        A, x = upper * 2.0, matrix([4.0, 2.0])
        klu.solve(A, Fs, klu.numeric(A, Fs), x)
        self.assertEqual(list(x), [1.0, 1.0])

    def test_rhs_length_overflow(self):
        A = diag(2)
        for module in (klu, umfpack):
            Fs = module.symbolic(A)
            Fn = module.numeric(A, Fs)
            F = (Fs, Fn) if module is klu else (Fn,)
            args = {'nrhs': 3, 'ldB': 2**30}
            with self.assertRaises(TypeError):
                module.linsolve(A, matrix(1.0, (2, 1)), **args)
            with self.assertRaises(TypeError):
                module.solve(A, *F, matrix(1.0, (2, 1)), **args)


class TestMiscSolvers(unittest.TestCase):

    dims = {'l': 1, 'q': [2], 's': [3]}
    full, packed, diagonal = 12, 9, 6

    def calls(self, x, y, d, p, dims):
        """Every function, with arguments of the documented lengths."""
        ms = misc_solvers
        return {
            'scale2': lambda: ms.scale2(d, x, dims),
            'pack': lambda: ms.pack(x, p, dims),
            'pack2': lambda: ms.pack2(x, dims),
            'unpack': lambda: ms.unpack(p, y, dims),
            'sprod': lambda: ms.sprod(x, y, dims),
            'sprod_diag': lambda: ms.sprod(x, d, dims, diag='D'),
            'sinv': lambda: ms.sinv(x, d, dims),
            'trisc': lambda: ms.trisc(x, dims),
            'triusc': lambda: ms.triusc(x, dims),
            'sdot': lambda: ms.sdot(x, y, dims),
            'max_step': lambda: ms.max_step(x, dims),
        }

    def vectors(self):
        return {'x': matrix(1.0, (self.full, 1)),
                'y': matrix(1.0, (self.full, 1)),
                'd': matrix([3.0, 3.0, 1.0, 1.0, 1.0, 1.0]),
                'p': matrix(1.0, (self.packed, 1))}

    def check(self, exc, names=None, **changed):
        for name in self.calls(None, None, None, None, None):
            if names and name not in names:
                continue
            args = dict(self.vectors(), dims=self.dims)
            args.update(changed)
            with self.subTest(name=name), self.assertRaises(exc):
                self.calls(**args)[name]()

    def test_valid(self):
        for name in self.calls(None, None, None, None, None):
            with self.subTest(name=name):
                self.calls(**self.vectors(), dims=self.dims)[name]()

    def test_types(self):
        for bad in (None, 1.0, matrix(1, (12, 1)), matrix(1j, (12, 1)),
                    diag(12)):
            self.check(TypeError, x=bad, y=bad, d=bad, p=bad)

    def test_lengths(self):
        self.check(TypeError, x=matrix(1.0, (self.full - 1, 1)),
                   y=matrix(1.0, (self.full - 1, 1)))
        self.check(TypeError, ('scale2', 'sprod_diag', 'sinv'),
                   d=matrix(1.0, (self.diagonal - 1, 1)))
        self.check(TypeError, ('pack', 'unpack'),
                   p=matrix(1.0, (self.packed - 1, 1)))

    def test_dims(self):
        self.check(TypeError, dims=None)
        self.check(KeyError, dims={})
        for key in 'lqs':
            self.check(KeyError, dims={k: v for k, v in self.dims.items()
                                       if k != key})
        for change in ({'q': 2}, {'s': None}, {'l': 1.5}, {'q': [None]}):
            self.check(TypeError, dims=dict(self.dims, **change))
        for change in ({'l': -1}, {'q': [0]}, {'s': [-1]}, {'s': [2**17]},
                       {'l': 2**31}, {'s': [46340, 46340]}):
            self.check(ValueError, dims=dict(self.dims, **change))

    def test_offsets(self):
        x, p = self.vectors()['x'], self.vectors()['p']
        ms = misc_solvers
        for offset in (-1, 1, 2**31 - 1):
            for call in (
                    lambda: ms.pack(x, p, self.dims, offsetx=offset),
                    lambda: ms.pack(x, p, self.dims, offsety=offset),
                    lambda: ms.unpack(p, x, self.dims, offsetx=offset),
                    lambda: ms.unpack(p, x, self.dims, offsety=offset),
                    lambda: ms.trisc(x, self.dims, offset),
                    lambda: ms.triusc(x, self.dims, offset),
                    lambda: ms.symm(matrix(1.0, (3, 3)), 3, offset)):
                with self.assertRaises(TypeError):
                    call()
        with self.assertRaises(ValueError):
            ms.sdot(x, x, self.dims, mnl=-1)

    def test_symm(self):
        for n in (4, 300, 2**31 - 1):
            with self.assertRaises(TypeError):
                misc_solvers.symm(matrix(0.0, (3, 3)), n)
        with self.assertRaises(TypeError):
            misc_solvers.symm(None, 3)

        x = matrix([9.0, 1.0, 2.0, 0.0, 3.0])
        misc_solvers.symm(x, 2, offset=1)
        self.assertEqual(list(x), [9.0, 1.0, 2.0, 2.0, 3.0])

    def test_max_step_sigma(self):
        x = matrix([2.0, 0.0, 0.0, 3.0])
        dims = {'l': 0, 'q': [], 's': [2]}
        self.assertAlmostEqual(misc_solvers.max_step(x, dims, 0, None), -2.0)
        with self.assertRaises(TypeError):
            misc_solvers.max_step(x, dims, 0, matrix(0.0, (1, 1)))
        sigma = matrix(0.0, (2, 1))
        misc_solvers.max_step(x, dims, 0, sigma)
        self.assertEqual(list(sigma), [2.0, 3.0])

    def test_scale(self):
        def scaling(**changed):
            one = matrix(1.0, (1, 1))
            W = {'d': one, 'di': one, 'v': [matrix([1.0, 0.0])],
                 'beta': [1.0], 'r': [matrix([[1.0, 0.0], [0.0, 1.0]])],
                 'rti': [matrix([[1.0, 0.0], [0.0, 1.0]])]}
            W.update(changed)
            return {k: v for k, v in W.items() if v is not Ellipsis}

        for inverse in 'NI':
            x = matrix(1.0, (7, 2))
            misc_solvers.scale(x, scaling(), inverse=inverse)
            for bad in (None, matrix(1.0, (6, 2)), matrix(1, (7, 2))):
                with self.assertRaises(TypeError):
                    misc_solvers.scale(bad, scaling(), inverse=inverse)

        with self.assertRaises(TypeError):
            misc_solvers.scale(x, None)
        for key in ('d', 'v', 'beta', 'r'):
            with self.assertRaises(KeyError):
                misc_solvers.scale(x, scaling(**{key: ...}))
            with self.assertRaises(TypeError):
                misc_solvers.scale(x, scaling(**{key: 1}))
        for key, value in (('v', [None]), ('beta', [None]), ('r', [None]),
                           ('r', [matrix(1.0, (2, 1))])):
            with self.assertRaises(TypeError):
                misc_solvers.scale(x, scaling(**{key: value}))
        with self.assertRaises(ValueError):
            misc_solvers.scale(x, scaling(beta=[]))


class TestOSQP(unittest.TestCase):

    def setUp(self):
        try:
            from kvxopt import osqp
        except ImportError:
            self.skipTest("OSQP not available")
        self.osqp = osqp
        self.saved = osqp.options
        osqp.options = {'verbose': 0}
        # minimize x subject to 0 <= x <= 1
        self.args = (matrix([1.0]), diag(1, 1.0), matrix([0.0]),
                     matrix([1.0]))

    def tearDown(self):
        self.osqp.options = self.saved

    def test_unknown_option(self):
        for name in ('foo', 'x' * 300, '\u00f1' * 80):
            options = {'verbose': 0, name: 1}
            with self.assertWarnsRegex(RuntimeWarning, name):
                sol = self.osqp.solve(*self.args, None, options)
            self.assertEqual(sol[0], 'solved')

    def test_warnings_as_errors(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            for options in ({'foo': 1}, {'rho': 'a'}, {'max_iter': 1.5},
                            {'polish': 'a'}):
                with self.assertRaises(RuntimeWarning):
                    self.osqp.solve(*self.args, None, options)

    def test_option_overflow(self):
        with self.assertRaises(OverflowError):
            self.osqp.solve(*self.args, None, {'max_iter': 2**70})

    def test_options_not_a_dict(self):
        self.osqp.options = 5
        with self.assertRaises(AttributeError):
            self.osqp.solve(*self.args)
        del self.osqp.options
        with self.assertRaises(AttributeError):
            self.osqp.solve(*self.args)

    @unittest.skipUnless(sys.implementation.name == 'cpython', "refcounts")
    def test_options_refcount(self):
        options = self.osqp.options
        self.osqp.solve(*self.args)
        before = sys.getrefcount(options)
        for _ in range(10):
            self.osqp.solve(*self.args)
        self.assertEqual(sys.getrefcount(options), before)

    def test_invalid_problem(self):
        q, A, l, u = self.args
        with self.assertRaisesRegex(ValueError, "OSQP"):
            self.osqp.solve(q, A, u, l)
        with self.assertRaisesRegex(ValueError, "OSQP"):
            self.osqp.solve(*self.args, None, {'verbose': 0, 'max_iter': -1})

    def test_qp_missing_b(self):
        q, G, _, h = self.args
        with self.assertRaises(TypeError):
            self.osqp.qp(q, G, h, G)
        with self.assertRaises(TypeError):
            self.osqp.qp(q, G, h, G, None)


class TestBufferLengths(unittest.TestCase):
    """
    The lengths needed by an increment, a leading dimension or an offset do not
    always fit in an int. The checks must not overflow.
    """
    INT_MAX, INT_MIN = 2**31 - 1, -2**31
    # Twice this number does not fit in an int, or wraps to a small one
    BIG = 2**30 + 1

    def setUp(self):
        self.A = matrix(1.0, (3, 3))
        self.x = matrix(1.0, (3, 1))
        self.y = matrix(1.0, (3, 1))

    def assertTooSmall(self, f, *args, **kwargs):
        with self.subTest(f=f.__name__, **kwargs):
            with self.assertRaisesRegex(TypeError, 'is too small'):
                f(*args, **kwargs)

    def test_base(self):
        A, x, y = self.A, self.x, self.y
        for M in (A, sparse(A)):
            for f in (base.gemv, base.symv):
                for inc in ('incx', 'incy'):
                    for value in (self.INT_MIN, self.BIG, -self.BIG):
                        self.assertTooSmall(f, M, x, y, **{inc: value})
                for offset in ('offsetA', 'offsetx', 'offsety'):
                    self.assertTooSmall(f, M, x, y, **{offset: self.INT_MAX})
            self.assertTooSmall(base.gemv, M, x, y, trans='T',
                                incx=self.INT_MIN)
        self.assertEqual(list(y), [1.0] * 3)

    def test_blas_vectors(self):
        A, x, y = self.A, self.x, self.y
        for f in (blas.swap, blas.copy, blas.axpy, blas.dot, blas.dotu):
            self.assertTooSmall(f, x, y, n=3, incx=self.INT_MIN,
                                incy=self.INT_MIN)
            self.assertTooSmall(f, x, y, n=3, incx=self.BIG, incy=self.BIG)
            self.assertTooSmall(f, x, y, n=2, offsety=self.INT_MAX)
        for f in (blas.nrm2, blas.asum, blas.iamax):
            self.assertTooSmall(f, x, n=3, inc=self.BIG)
            self.assertTooSmall(f, x, n=2, offset=self.INT_MAX)
        self.assertTooSmall(blas.scal, 2.0, x, n=3, inc=self.BIG)
        self.assertTooSmall(blas.scal, 2.0, x, n=2, offset=self.INT_MAX)
        for inc in (self.INT_MIN, self.BIG):
            self.assertTooSmall(blas.gemv, A, x, y, incx=inc)
            self.assertTooSmall(blas.gbmv, A, 3, 0, x, y, incx=inc)
            self.assertTooSmall(blas.symv, A, x, y, incx=inc)
            self.assertTooSmall(blas.sbmv, A, x, y, incx=inc)
            self.assertTooSmall(blas.trmv, A, x, incx=inc)
            self.assertTooSmall(blas.trsv, A, x, incx=inc)
            self.assertTooSmall(blas.ger, x, y, A, incx=inc)
            self.assertTooSmall(blas.syr, x, A, incx=inc)
            self.assertTooSmall(blas.syr2, x, y, A, incx=inc)

    def test_blas_matrices(self):
        A, B = self.A, matrix(1.0, (3, 3))
        self.assertTooSmall(blas.gemv, A, self.x, self.y, ldA=self.BIG)
        self.assertTooSmall(blas.ger, self.x, self.y, A, ldA=self.BIG)
        self.assertTooSmall(blas.gemm, A, A, B, ldB=self.BIG)
        self.assertTooSmall(blas.symm, A, A, B, ldB=self.BIG)
        self.assertTooSmall(blas.syrk, A, B, ldA=self.BIG)
        self.assertTooSmall(blas.trsm, A, B, ldB=self.BIG)

    def test_lapack(self):
        A, B, x, y = self.A, matrix(1.0, (3, 3)), self.x, self.y
        ipiv = matrix([1, 2, 3])
        self.assertTooSmall(lapack.potrf, A, ldA=self.BIG)
        self.assertTooSmall(lapack.potrs, A, B, ldB=self.BIG)
        self.assertTooSmall(lapack.getrf, A, ipiv, ldA=self.BIG)
        self.assertTooSmall(lapack.lacpy, A, B, ldA=self.BIG)
        self.assertTooSmall(lapack.geqrf, A, x, ldA=self.BIG)
        self.assertTooSmall(lapack.orgqr, A, x, ldA=self.BIG)
        self.assertTooSmall(lapack.pttrf, x, y, offsete=self.INT_MAX)
        self.assertTooSmall(lapack.syev, A, x, offsetW=self.INT_MAX)
        self.assertTooSmall(lapack.larfg, matrix(1.0), x,
                            offsetx=self.INT_MAX)

    def test_single_element(self):
        # Any increment is valid for a vector with one element
        for M in (matrix(2.0), sparse(matrix(2.0))):
            for f in (base.gemv, base.symv):
                y = matrix(1.0)
                f(M, matrix(3.0), y, beta=1.0, incx=self.INT_MIN,
                  incy=self.INT_MIN)
                self.assertEqual(y[0], 7.0)


class TestSolvers(unittest.TestCase):

    def test_sdp_block_not_square(self):
        c = matrix(1.0)
        for G in (matrix(1.0, (3, 1)), spmatrix(1.0, [0], [0], (3, 1))):
            with self.assertRaisesRegex(TypeError, r"Gs\[1\]"):
                solvers.sdp(c, Gs=[matrix(1.0), G],
                            hs=[matrix(1.0), matrix(1.0)])

    def test_custom_y_requires_b(self):
        def F(x=None, z=None):
            if x is None: return 0, matrix(0.0, (2, 1))
            return matrix(0.0), matrix(0.0, (1, 2))

        def A(x, y, trans='N', alpha=1.0, beta=0.0):
            pass

        def kkt(*args):
            raise AssertionError("the KKT solver must not be called")

        q, options = matrix(1.0, (2, 1)), {'kktsolver': kkt, 'ynewcopy': matrix}
        with self.assertRaisesRegex(ValueError, 'requires b'):
            solvers.coneqp(spmatrix(1.0, range(2), range(2)), q, **options)
        with self.assertRaisesRegex(ValueError, 'requires b'):
            solvers.cpl(q, F, A=A, **options)
        with self.assertRaisesRegex(ValueError, 'requires b'):
            solvers.cp(F, A=A, **options)


if __name__ == '__main__':
    unittest.main()
