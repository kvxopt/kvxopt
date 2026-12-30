"""The @ operator, and NumPy and SciPy objects as indices, values and input."""
import unittest
from array import array

from kvxopt import matrix, spmatrix, sparse, spdiag, mul, div, max, min

try:
    import numpy as np
except ImportError:
    np = None

try:
    import scipy.sparse as sp
except ImportError:
    sp = None

needs_numpy = unittest.skipIf(np is None, "NumPy not available")
needs_scipy = unittest.skipIf(sp is None, "SciPy not available")


class Base(unittest.TestCase):

    def setUp(self):
        self.A = matrix([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))
        self.S = spmatrix([1.0, 2.0, 3.0], [0, 1, 1], [0, 0, 2], (2, 3))

    def check(self, actual, expected):
        """Same class, type, size and coefficients"""
        self.assertIs(type(actual), type(expected))
        self.assertEqual(actual.typecode, expected.typecode)
        self.assertEqual(actual.size, expected.size)
        self.assertEqual(list(matrix(actual)), list(matrix(expected)))


class TestMatmul(Base):

    def test_same_as_product(self):
        left = [self.A, self.S, matrix(range(6), (2, 3)),
                matrix(1j, (2, 3)), spmatrix([1j], [1], [2], (2, 3))]
        for x in left:
            for y in [z.T for z in left]:
                self.check(x @ y, x * y)
                self.check(y @ x, y * x)
        self.assertEqual((left[2] @ left[2].T).typecode, 'i')

    def test_values(self):
        self.assertEqual(list(self.A @ self.A.T), [35.0, 44.0, 44.0, 56.0])

    def test_in_place(self):
        x = y = matrix([1.0, 2.0, 3.0, 4.0], (2, 2))
        x @= matrix([0.0, 1.0, 1.0, 0.0], (2, 2))
        self.assertEqual(list(x), [3.0, 4.0, 1.0, 2.0])
        self.assertEqual(list(y), [1.0, 2.0, 3.0, 4.0])

    def test_incompatible_dimensions(self):
        for x in (self.A, self.S):
            for y in (self.A, self.S):
                with self.assertRaises(TypeError):
                    x @ y

    def test_one_by_one_is_not_a_scalar(self):
        row, column = matrix([1.0, 2.0], (1, 2)), matrix([1.0, 2.0])
        for one in (matrix(3.0), sparse(matrix(3.0))):
            for r, c in ((row, column), (sparse(row), sparse(column))):
                self.assertEqual((one @ r).size, (1, 2))
                self.assertEqual(list(matrix(one @ r)), [3.0, 6.0])
                self.assertEqual((c @ one).size, (2, 1))
                self.assertEqual(list(matrix(c @ one)), [3.0, 6.0])
                with self.assertRaises(TypeError):
                    one @ c
                with self.assertRaises(TypeError):
                    r @ one
        self.assertEqual(list(matrix(3.0) @ matrix(2.0)), [6.0])

    def test_scalars_are_refused(self):
        for x in (self.A, self.S):
            for c in (2, 2.0, 2j, 'a', None, [1.0]):
                with self.assertRaises(TypeError):
                    x @ c
                with self.assertRaises(TypeError):
                    c @ x

    def test_empty(self):
        x = matrix(0.0, (2, 0))
        self.check(x @ x.T, matrix(0.0, (2, 2)))
        self.assertEqual((x.T @ x).size, (0, 0))
        s = spmatrix([], [], [], (2, 0))
        self.assertEqual((s @ s.T).size, (2, 2))

    @needs_numpy
    def test_dense_and_array(self):
        a = np.arange(6.0).reshape(3, 2)
        for product, expected in ((self.A @ a, np.array(self.A) @ a),
                                  (a @ self.A, a @ np.array(self.A)),
                                  (self.A @ a[:, 0], np.array(self.A) @ a[:, 0])):
            self.assertIsInstance(product, np.ndarray)
            self.assertEqual(product.tolist(), expected.tolist())

    @needs_numpy
    def test_sparse_and_array(self):
        a = np.ones((3, 2))
        with self.assertRaises((TypeError, ValueError)):
            self.S @ a
        with self.assertRaises((TypeError, ValueError)):
            a @ self.S
        self.check(self.S @ matrix(a), self.S * matrix(a))


class TestIndexing(Base):

    def test_negative_columns(self):
        """A list of negative columns read outside of the matrix"""
        self.check(self.S[:, [-1]], self.S[:, 2])
        self.check(self.S[:, matrix([-1, -3])], self.S[:, [2, 0]])
        self.check(self.S[::-1, [-3]], self.S[::-1, 0])

    def test_large_integers(self):
        """2**32 was truncated to 0"""
        for x in (self.A, self.S):
            for index in (2**32, 2**70, (2**32, 0), (0, 2**70), [2**33]):
                with self.assertRaises(IndexError):
                    x[index]
                with self.assertRaises(IndexError):
                    x[index] = 1.0

    def test_out_of_range_is_index_error(self):
        for x in (self.A, self.S):
            with self.assertRaises(IndexError):
                x[[5], 0] = 1.0
            with self.assertRaises(IndexError):
                x[0, [5]]

    def test_ipset_bounds(self):
        """Indices outside of the matrix wrote outside of the arrays"""
        for f in (self.S.ipset, self.S.ipadd):
            for i, j in ((2, 0), (0, 3), (-3, 0), (0, -4)):
                with self.assertRaises(IndexError):
                    f(1.0, i, j)
                with self.assertRaises(TypeError):
                    f(1.0, [i], [j])
            with self.assertRaises(TypeError):
                f(1.0, ['a'], [0])
            with self.assertRaises(TypeError):
                f(1.0, [0], ['a'])
            with self.assertRaises(TypeError):
                f(['a'], [0], [0])
        self.S.ipset(7.0, -1, -1)
        self.S.ipadd([1.0], [-1], [-1])
        self.assertEqual(self.S[1, 2], 8.0)

    def test_buffers(self):
        self.check(self.A[array('i', [0, -1])], self.A[[0, -1]])
        with self.assertRaises(TypeError):
            self.A[b'\0']

    @needs_numpy
    def test_integers(self):
        for x in (self.A, self.S):
            for t in (np.int8, np.uint8, np.int32, np.int64, np.uint64, np.intp):
                self.assertEqual(x[t(2)], x[2])
                self.assertEqual(x[t(1), t(2)], x[1, 2])
                self.assertEqual(x[1, t(2)], x[1, 2])
                self.check(x[t(1), :], x[1, :])
                self.check(x[:, t(1)], x[:, 1])
                self.check(x[[t(1), t(2)]], x[[1, 2]])
            self.assertEqual(x[np.int64(-1)], x[-1])
            self.assertEqual(x[np.array(1)], x[1])
            for index in (np.int64(6), np.uint64(2**64 - 1), (np.int64(0), np.int64(3))):
                with self.assertRaises(IndexError):
                    x[index]

    @needs_numpy
    def test_integer_arrays(self):
        rows, columns = np.array([1, 0]), np.array([2, -3], dtype=np.int32)
        for x in (self.A, self.S):
            self.check(x[np.array([0, 5, -1])], x[[0, 5, -1]])
            self.check(x[rows, columns], x[[1, 0], [2, -3]])
            self.check(x[:, columns], x[:, [2, -3]])
            self.check(x[rows, 1], x[[1, 0], 1])
            self.check(x[np.arange(6)[::-2]], x[[5, 3, 1]])
            with self.assertRaises(IndexError):
                x[np.array([6])]

    @needs_numpy
    def test_other_arrays_are_refused(self):
        for x in (self.A, self.S):
            for index in (np.array([True, False]), np.array([0.0]),
                          np.array(True), np.bool_(True),
                          np.float32(1), np.float64(1), np.zeros((1, 1, 1), int)):
                with self.assertRaises(TypeError):
                    x[index]
                with self.assertRaises(TypeError):
                    x[index, 0]
                with self.assertRaises(TypeError):
                    x[index] = 1.0


@needs_numpy
class TestValues(Base):

    def test_assign_scalars(self):
        for x in (self.A, self.S):
            for value in (np.int64(7), np.float32(7), np.float16(7), np.uint8(7),
                          np.float64(7), np.array(7)):
                for index in (0, np.int64(0), (0, 0), (np.int64(1), 2), [1, 2],
                              np.array([1, 2]), slice(None), ([0], [1]),
                              (np.array([0, 1]), slice(None))):
                    y, z = +x, +x
                    y[index] = value
                    z[index] = 7.0
                    self.check(y, z)

    def test_assign_type(self):
        x = matrix([1, 2, 3])
        x[0] = np.int64(2**62 + 1)
        self.assertEqual(x[0], 2**62 + 1)
        x[1] = np.bool_(True)
        self.assertEqual(x[1], 1)
        for value in (np.float32(1), np.complex64(1), np.ones(3, np.float32)):
            with self.assertRaises(TypeError):
                x[:] = value
        with self.assertRaises(OverflowError):
            x[0] = np.uint64(2**63)
        with self.assertRaises(TypeError):
            self.A[0] = np.complex64(1j)
        z = matrix(0j, (2, 1))
        z[0] = np.complex64(1 + 2j)
        self.assertEqual(z[0], 1 + 2j)

    def test_assign_arrays(self):
        for x in (self.A, self.S):
            for t in (np.float32, np.int8, np.bool_):
                values = np.array([[1, 0, 1], [0, 1, 1]], dtype=t)
                y = +x
                y[:, :] = values
                self.assertEqual(list(matrix(y)), [1.0, 0.0, 0.0, 1.0, 1.0, 1.0])

    def test_rejected_values_are_released(self):
        """A rejected assignment kept its converted value alive"""
        import tracemalloc
        x = matrix(0, (2, 3))
        cases = [(x, slice(None), np.ones(6)),
                 (self.A, (slice(None), slice(None)), np.ones((2, 2))),
                 (self.S, slice(None), np.ones(6, complex)),
                 (self.S, ([9], 0), np.ones(1)),
                 (self.S, 0, np.ones(2))]
        for a, index, value in cases:
            def assign():
                with self.assertRaises((TypeError, IndexError)):
                    a[index] = value
            assign()
            tracemalloc.start()
            for _ in range(200):
                assign()
            used = tracemalloc.get_traced_memory()[0]
            tracemalloc.stop()
            self.assertLess(used, 10000)

    def test_values_of_sparse(self):
        self.S.V = np.float32(2)
        self.assertEqual(list(self.S.V), [2.0, 2.0, 2.0])
        self.S.ipset(np.float32(5), np.int64(0), np.int64(0))
        self.S.ipadd(np.int64(1), np.array([0]), np.array([0]))
        self.assertEqual(self.S[0], 6.0)

    def test_elementwise(self):
        column = matrix([1.0, 2.0])
        self.assertEqual(list(mul(column, np.int64(3))), [3.0, 6.0])
        self.assertEqual(list(div(column, np.float32(2))), [0.5, 1.0])
        self.assertEqual(list(max(column, np.int64(2))), [2.0, 2.0])
        self.assertEqual(list(min(np.int64(1), column)), [1.0, 1.0])

    def test_elementwise_refuses_arrays(self):
        """An array was read as if it were a matrix"""
        for f in (mul, div, max, min):
            for args in ((self.A, np.ones((2, 3))), (np.ones((2, 3)), self.A)):
                with self.assertRaises(TypeError):
                    f(*args)


class TestConstructors(Base):

    def test_exported_shape(self):
        """matrix(x, size) exported the shape of x"""
        view = memoryview(self.A)
        self.assertEqual(view.shape, (2, 3))
        self.assertEqual(view.strides, (8, 16))
        self.assertEqual(memoryview(matrix(self.A, (3, 2))).shape, (3, 2))

    def test_too_large_integers(self):
        for args in ((2**70,), ([2**70],), ([1, 2**70],), ([[2**70]],)):
            with self.assertRaises(OverflowError):
                matrix(*args)
        with self.assertRaises(OverflowError):
            matrix(10**400, tc='d')
        self.assertEqual(matrix(2**70, tc='d')[0], 2.0**70)

    def test_64_bit_integers(self):
        """Windows returned the low 32 bits, and mul, max and min always did"""
        x = matrix([2**40, -2**40])
        self.assertEqual((x[0], x[0, 0], list(x)), (2**40, 2**40, [2**40, -2**40]))
        self.assertEqual(mul(2**40, 3), 3 * 2**40)
        self.assertEqual(max(2**40, 3), 2**40)
        self.assertEqual(min(-2**40, 3), -2**40)

    def test_bytes_are_refused(self):
        for x in (b'ab', bytearray(b'ab')):
            with self.assertRaises(TypeError):
                matrix(x)

    def test_sparse_typecode(self):
        """tc was ignored for sparse matrices"""
        self.assertEqual(sparse(self.S, tc='z').typecode, 'z')
        with self.assertRaises(TypeError):
            sparse(spmatrix(1j, [0], [0]), tc='d')

    @needs_numpy
    def test_to_numpy(self):
        self.assertEqual(np.array(self.A).tolist(), [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])

    @needs_numpy
    def test_array_types(self):
        for t, tc in ((np.bool_, 'i'), (np.int8, 'i'), (np.uint8, 'i'),
                      (np.int16, 'i'), (np.uint16, 'i'), (np.int32, 'i'),
                      (np.uint32, 'i'), (np.int64, 'i'), (np.uint64, 'i'),
                      (np.longlong, 'i'), (np.float16, 'd'), (np.float32, 'd'),
                      (np.float64, 'd'), (np.complex64, 'z'), (np.complex128, 'z')):
            a = np.array([[1, 0, 1], [0, 1, 1]], dtype=t)
            for b in (a, np.asfortranarray(a), a[::-1, ::-1][::-1, ::-1]):
                x = matrix(b)
                self.assertEqual((x.typecode, x.size), (tc, (2, 3)))
                self.assertEqual(list(x), [1, 0, 0, 1, 1, 1])
                self.assertEqual(list(matrix(b, tc='z')), [1, 0, 0, 1, 1, 1])
            x = matrix(a[0, 0], (2, 1))
            self.assertEqual((x.typecode, list(x)), (tc, [1, 1]))
            self.assertEqual(matrix([a[0, 0], a[0, 1]]).typecode, tc)

    @needs_numpy
    def test_array_values(self):
        self.assertEqual(list(matrix(np.array([-1, 127], np.int8))), [-1, 127])
        self.assertEqual(list(matrix(np.array([255], np.uint8))), [255])
        self.assertEqual(matrix(np.array([0.1], np.float32))[0], float(np.float32(0.1)))
        self.assertEqual(matrix(np.array([1.5], np.float16))[0], 1.5)
        self.assertEqual(matrix(np.array([1 - 2j], np.complex64))[0], 1 - 2j)
        big = np.array([2**64 - 1], np.uint64)
        self.assertEqual(matrix(big, tc='d')[0], 2.0**64)
        with self.assertRaises(OverflowError):
            matrix(big)
        with self.assertRaises(TypeError):
            matrix(np.ones(2, np.float32), tc='i')
        with self.assertRaises(TypeError):
            matrix(np.array(['a']))
        with self.assertRaises(TypeError):
            matrix(np.ones(2).astype('>f8' if np.little_endian else '<f8'))

    @needs_numpy
    def test_lists_of_scalars(self):
        index = [np.int64(0), np.int64(1)]
        x = spmatrix([np.float32(1), np.int64(2)], index, index)
        self.check(x, spmatrix([1.0, 2.0], [0, 1], [0, 1]))
        self.check(spmatrix(np.int64(3), index, np.array(index)), spmatrix(3, [0, 1], [0, 1]))
        self.check(spdiag([np.int64(1), np.float32(2)]), spdiag([1, 2.0]))
        self.check(sparse([matrix(1.0), np.int64(0)]), sparse([matrix(1.0), 0]))
        self.check(matrix([[np.int64(1), 2], [3, np.float64(4)]]), matrix([[1, 2], [3, 4.0]]))
        with self.assertRaises(TypeError):
            spmatrix(1.0, np.array([True]), [0])
        with self.assertRaises(TypeError):
            spmatrix(1.0, [0], np.array([0.0]))

    @needs_numpy
    def test_spdiag_refuses_arrays(self):
        with self.assertRaises(TypeError):
            spdiag([np.ones(2)])


class COO:
    """The part of the interface of a SciPy sparse matrix that KVXOPT uses"""

    def __init__(self, data, row, col, shape):
        self.data, self.row, self.col, self.shape = data, row, col, shape

    def tocoo(self):
        return self


class TestSciPy(Base):

    def test_interface(self):
        x = COO(array('d', [1, 2, 3, 0]), array('i', [0, 1, 1, 0]),
                array('i', [0, 0, 0, 1]), (2, 3))
        s = sparse(x)
        self.check(s, spmatrix([1.0, 5.0], [0, 1], [0, 0], (2, 3)))
        self.assertEqual(len(s), 2)
        self.assertEqual(sparse(x, tc='z').typecode, 'z')
        self.check(matrix(x), matrix([1.0, 5.0, 0.0, 0.0, 0.0, 0.0], (2, 3)))

    def test_invalid(self):
        d, i = array('d', [1]), array('i', [0])
        for x in (COO(d, i, i, (1,)), COO(d, i, i, None), COO(d, d, i, (1, 1)),
                  COO(None, i, i, (1, 1)), COO(d, array('i', [1]), i, (1, 1)),
                  COO(d, array('i', [0, 0]), i, (1, 1)), COO):
            with self.assertRaises(TypeError):
                sparse(x)
            with self.assertRaises(TypeError):
                sparse([[x]])

    @needs_scipy
    def test_formats(self):
        a = np.array([[1, 0, 2], [0, 3, 0]])
        for t, tc in ((np.float64, 'd'), (np.float32, 'd'), (np.int64, 'd'),
                      (np.bool_, 'd'), (np.complex128, 'z')):
            b = a.astype(t)
            for kind in (sp.csc_matrix, sp.csr_matrix, sp.coo_matrix, sp.lil_matrix,
                         sp.dok_matrix, sp.dia_matrix, sp.bsr_matrix, sp.csr_array):
                s = sparse(kind(b))
                self.check(s, sparse(matrix(b, tc=tc)))
                self.assertEqual(len(s), 3)

    def test_order_and_duplicates(self):
        """Unsorted entries, with repetitions, in more than one column"""
        rows, columns = [2, 0, 1, 2, 0, 2, 0], [1, 1, 3, 1, 0, 1, 3]
        for t, scale in (('d', 1.0), ('z', 1j)):
            values = [scale * k for k in range(1, 8)]
            expected = spmatrix(values, rows, columns, (3, 5))
            data = matrix(values)
            actual = sparse(COO(data, array('q', rows), array('i', columns), (3, 5)))
            self.check(actual, expected)
            self.assertEqual([list(x) for x in actual.CCS], [list(x) for x in expected.CCS])

    @needs_numpy
    def test_large_unsigned(self):
        i = np.array([0])
        x = COO(np.array([2**63], np.uint64), i, i, (1, 1))
        self.assertEqual(sparse(x)[0], 2.0**63)
        self.assertEqual(sparse(x, tc='z')[0], 2.0**63)

    @needs_scipy
    def test_blocks(self):
        x = sp.eye(2, format='csr')
        self.check(sparse([[x, x], [x, 2 * x]]),
                   sparse([[spdiag([1.0, 1.0])] * 2, [spdiag([1.0, 1.0]), spdiag([2.0, 2.0])]]))
        self.check(spdiag([x, 3.0]), spdiag([1.0, 1.0, 3.0]))
        self.check(matrix([x, x]), matrix([matrix(x), matrix(x)]))
        self.assertEqual(sparse(sp.csc_matrix((0, 3))).size, (0, 3))


if __name__ == '__main__':
    unittest.main()
