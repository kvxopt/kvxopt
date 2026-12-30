import unittest, os, tempfile
from kvxopt import matrix, normal, setseed
from kvxopt.modeling import op, variable, dot, max, sum

class TestModeling(unittest.TestCase):

    def test_exceptions(self):
        with self.assertRaises(TypeError):
            x = variable(0)

    def test_case1(self):
        x = variable()
        y = variable()
        c1 = ( 2*x+y <= 3 )
        c2 = ( x+2*y <= 3 )
        c3 = ( x >= 0 )
        c4 = ( y >= 0 )
        lp1 = op(-4*x-5*y, [c1,c2,c3,c4])
        print(repr(x))
        print(str(x))
        print(repr(lp1))
        print(str(lp1))
        lp1.solve()
        print(repr(x))
        print(str(x))
        self.assertTrue(lp1.status == 'optimal')

    def test_case2(self):
        x = variable(2)
        A = matrix([[2.,1.,-1.,0.], [1.,2.,0.,-1.]])
        b = matrix([3.,3.,0.,0.])
        c = matrix([-4.,-5.])
        ineq = ( A*x <= b )
        lp2 = op(dot(c,x), ineq)
        lp2.solve()
        self.assertAlmostEqual(lp2.objective.value()[0], -9.0, places=4)

    def test_case3(self):
        m, n = 500, 100
        setseed(100)
        A = normal(m,n)
        b = normal(m)

        x1 = variable(n)
        lp1 = op(max(abs(A*x1-b)))
        lp1.solve()
        self.assertTrue(lp1.status == 'optimal')

        x2 = variable(n)
        lp2 = op(sum(abs(A*x2-b)))
        lp2.solve()
        self.assertTrue(lp2.status == 'optimal')

        x3 = variable(n)
        lp3 = op(sum(max(0, abs(A*x3-b)-0.75, 2*abs(A*x3-b)-2.25)))
        lp3.solve()
        self.assertTrue(lp3.status == 'optimal')

    def test_loadfile(self):
        lp = op()
        lp.fromfile(os.path.join(os.path.dirname(__file__),"boeing2.mps"))
        lp.solve()
        self.assertTrue(lp.status == 'optimal')

    def test_tofile_unused_variables(self):
        # x[1] and y do not appear in any function: they have no column
        x, y, z = variable(3, 'x'), variable(1, 'y'), variable(2, 'z')
        lp = op(x[0] - x[2] + 0*y, [x[0] >= 1, x[2] <= 2, z[1] >= 0, z[1] <= 1])
        with tempfile.TemporaryDirectory() as d:
            name = os.path.join(d, 'lp.mps')
            lp.tofile(name)
            lp2 = op()
            lp2.fromfile(name)
            with open(name) as f: text = f.read()
        self.assertEqual({v.name for v in lp2.variables()},
                         {'x_0', 'x_2', 'z_1'})
        bounds = text[text.index('BOUNDS'):].split('\n')[1:-2]
        self.assertEqual([b.split() for b in bounds],
                         [['FR', 'x_0'], ['FR', 'x_2'], ['FR', 'z_1']])
        lp2.solve()
        self.assertEqual(lp2.status, 'optimal')
        self.assertAlmostEqual(lp2.objective.value()[0], -1.0, places=5)


# The example of CVXOPT issue 103.
TESTPROB = """NAME TESTPROB
ROWS
 N COST
 L LIM1
 G LIM2
 E MYEQN
COLUMNS
 XONE COST 1 LIM1 1
 XONE LIM2 1
 YTWO COST 4 LIM1 1
 YTWO MYEQN -1
 ZTHREE COST 9 LIM2 1
 ZTHREE MYEQN 1
RHS
 RHS1 LIM1 5 LIM2 10
 RHS1 MYEQN 7
BOUNDS
 UP BND1 XONE 4
 LO BND1 YTWO -1
 UP BND1 YTWO 1
ENDATA
"""

class TestMPS(unittest.TestCase):

    def read(self, text, **kwargs):
        fd, name = tempfile.mkstemp(suffix='.mps')
        try:
            with os.fdopen(fd, 'w') as f: f.write(text)
            lp = op()
            lp.fromfile(name, **kwargs)
        finally:
            os.remove(name)
        return lp

    def solve(self, lp):
        lp.solve(options={'show_progress': False})
        self.assertEqual(lp.status, 'optimal')
        return lp.objective.value()[0], \
            dict((v.name, v.value[0]) for v in lp.variables())

    def check_testprob(self, lp):
        cost, x = self.solve(lp)
        self.assertAlmostEqual(cost, 54.0, places=4)
        self.assertAlmostEqual(x['XONE'], 4.0, places=4)
        self.assertAlmostEqual(x['YTWO'], -1.0, places=4)
        self.assertAlmostEqual(x['ZTHREE'], 6.0, places=4)

    def test_free(self):
        for kwargs in ({}, {'format': 'free'}):
            lp = self.read(TESTPROB, **kwargs)
            self.assertEqual(lp.name, 'TESTPROB')
            self.check_testprob(lp)
        # tabs, and no labels for the RHS and BOUNDS vectors
        text = TESTPROB.replace(' RHS1 ', ' ').replace(' BND1 ', ' ')
        self.assertNotEqual(text, TESTPROB)
        self.check_testprob(self.read(text))
        self.check_testprob(self.read(text.replace(' ', '\t')))

    def test_free_partly_aligned(self):
        # Free format, where all lines but the last ones could be fixed
        # format.  These must not be skipped as bounds of another vector.
        row = " %-2s %s\n"
        col = "    %-8s  %-8s  %12s\n"
        head = "NAME          LONG_PROBLEM_NAME\nROWS\n" + row %('N','cost') + \
            row %('G','r') + "COLUMNS\n" + col %('x','cost','-1') + \
            col %('x','r','1') + "RHS\n" + col %('S','r','-9') + "BOUNDS\n" + \
            " LO B         x                   -1\n"
        for line in (" UP B x 4\n", " UP B    x  4\n", " UP B     x   4\n",
            " UP B x        4\n"):
            lp = self.read(head + line + "ENDATA\n")
            self.assertEqual(lp.name, 'LONG_PROBLEM_NAME')
            self.assertEqual(len(lp.inequalities()), 3)
            self.assertAlmostEqual(self.solve(lp)[0], -4.0, places=4)
        # A second vector of bounds is still ignored.
        lp = self.read(head + " UP B2        x                    4\nENDATA\n")
        self.assertEqual(len(lp.inequalities()), 2)

    def test_free_continuation(self):
        # repeated column labels can be omitted, and codes can be lowercase
        text = TESTPROB
        for old, new in ((' XONE LIM2 1', ' LIM2 1'), 
            (' ZTHREE COST 9 LIM2 1\n ZTHREE MYEQN 1', 
                ' ZTHREE COST 9\n LIM2 1 MYEQN 1'),
            (' L LIM1', ' l LIM1'), (' UP BND1 XONE', ' up BND1 XONE')):
            self.assertIn(old, text)
            text = text.replace(old, new)
        self.check_testprob(self.read(text))

    def test_free_long_names(self):
        # names as in CVXOPT issue 208
        text = TESTPROB
        for old, new in (('LIM1', '1,Mo_1,C'), ('LIM2', '1,Mo_1,C_long'),
            ('MYEQN', '1,Mo_1,C_longer')):
            text = text.replace(old, new)
        lp = self.read(text)
        self.assertEqual(sorted(c.name for c in lp.constraints() if c.name),
            ['1,Mo_1,C', '1,Mo_1,C_long', '1,Mo_1,C_longer'])
        self.check_testprob(lp)

    def test_free_bounds(self):
        head = "NAME\nROWS\n N obj\n G c\nCOLUMNS\n x obj 1 c 1\n" \
            " y obj 1 c 1\nRHS\n c -7\nBOUNDS\n"
        def types(lines):
            lp = self.read(head + lines + "ENDATA\n")
            return len(lp.inequalities()), len(lp.equalities())
        # c and the bounds of x and y
        self.assertEqual(types(""), (3,0))
        for line in (" FR x", " FR B x", " FR x 0", " FR B x 0", " MI x", 
            " LO x -inf"):
            self.assertEqual(types(line + "\n"), (2,0))
        for line in (" UP x 2", " UP B x 2"):
            self.assertEqual(types(line + "\n"), (4,0))
        for line in (" UP x inf", " PL x", " PL B x", " UP A x inf\n UP B x 1"):
            self.assertEqual(types(line + "\n"), (3,0))
        self.assertEqual(types(" FX x 2\n"), (2,1))
        for line in (" BV x", " BV B x", " UP B z 1", " UP x", " LO x inf",
            " UP x nan", " FX x inf"):
            with self.assertRaises(ValueError):
                types(line + "\n")

    def test_fixed_names_with_spaces(self):
        row = " %-2s %-8s\n"
        col = "    %-8s  %-8s  %12s   %-8s  %12s\n"
        text = "NAME          MY PROB\nROWS\n" + row %('N','THE COST') + \
            row %('G','ROW 1') + "COLUMNS\n" + \
            col %('X 1','THE COST','1.0','ROW 1','1.0') + \
            col %('X 2','THE COST','2.0','ROW 1','1.0') + "RHS\n" + \
            col %('MY RHS','ROW 1','3.0','','') + "BOUNDS\n" + \
            " UP MY BND    X 1                2.0\nENDATA\n"
        for kwargs in ({}, {'format': 'fixed'}):
            lp = self.read(text, **kwargs)
            self.assertEqual(lp.name, 'MY PROB')
            cost, x = self.solve(lp)
            self.assertAlmostEqual(cost, 4.0, places=4)
            self.assertAlmostEqual(x['X 1'], 2.0, places=4)
            self.assertAlmostEqual(x['X 2'], 1.0, places=4)
        # text between the fields, which only the fixed format ignores
        line = col %('MY RHS','ROW 1','3.0','','')
        self.assertIn(line, text)
        lp = self.read(text.replace(line, line[:22] + '##' + line[24:]))
        self.assertAlmostEqual(self.solve(lp)[0], 4.0, places=4)
        with self.assertRaises(ValueError):
            self.read(text, format='free')

    def test_same_problem(self):
        # boeing2.mps, rewritten in free format
        name = os.path.join(os.path.dirname(__file__), "boeing2.mps")
        with open(name) as f: text = f.read()
        free = '\n'.join(' ' + ' '.join(l.split()) if l[:1] == ' ' else l
            for l in text.split('\n'))
        self.assertNotEqual(free, text)
        lps = [self.read(text), self.read(text, format='fixed'), 
            self.read(free), self.read(free, format='free')]
        costs = [self.solve(lp)[0] for lp in lps]
        for lp, cost in zip(lps, costs):
            self.assertEqual(repr(lp), repr(lps[0]))
            self.assertAlmostEqual(cost / -315.01872802, 1.0, places=5)

    def test_other_objectives(self):
        # rows of type 'N' after the first one are ignored
        text = TESTPROB.replace(' N COST\n', ' N COST\n N OTHER\n')
        text = text.replace(' XONE LIM2 1\n', ' XONE LIM2 1 OTHER 5\n')
        self.check_testprob(self.read(text))

    def test_errors(self):
        for old, new, error in (
            ('ROWS', 'OBJSENSE\n MAX\nROWS', ValueError),
            ('ROWS', 'OBJSENSE MAX\nROWS', ValueError),
            ('RHS\n', "RHS\n RHS1 LIM9 1\n", KeyError),
            ('BOUNDS', 'QUADOBJ\n XONE XONE 1\nBOUNDS', SyntaxError),
            (' XONE LIM2 1\n', " M 'MARKER' 'INTORG'\n XONE LIM2 1\n", 
                ValueError),
            (' XONE LIM2 1\n', ' XONE LIM2\n', KeyError),
            (' XONE LIM2 1\n', ' XONE\n', ValueError),
            ('ENDATA\n', '', SyntaxError)):
            self.assertIn(old, TESTPROB)
            for kwargs in ({}, {'format': 'free'}):
                with self.assertRaises((error, KeyError) if not kwargs else 
                    error):
                    self.read(TESTPROB.replace(old, new), **kwargs)
        self.check_testprob(self.read(TESTPROB.replace('ROWS', 
            'OBJSENSE\n MIN\nROWS')))
        with self.assertRaises(ValueError):
            self.read(TESTPROB, format='other')

    def test_error_keeps_problem(self):
        x = variable()
        lp = op(x, [x >= 1], 'before')
        fd, name = tempfile.mkstemp(suffix='.mps')
        try:
            with os.fdopen(fd, 'w') as f: 
                f.write(TESTPROB.replace('ENDATA\n', ''))
            with self.assertRaises((SyntaxError, KeyError)): 
                lp.fromfile(name)
        finally:
            os.remove(name)
        self.assertEqual(lp.name, 'before')
        self.assertAlmostEqual(self.solve(lp)[0], 1.0, places=4)


if __name__ == '__main__':
    unittest.main()
