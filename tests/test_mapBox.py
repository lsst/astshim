import unittest

import numpy as np
from numpy.testing import assert_allclose

import astshim as ast
from astshim.test import MappingTestCase


class TestMapBox(MappingTestCase):

    def test_MapBox(self):
        """Test MapBox for the simple case of a shift and zoom"""
        shift = np.array([1.5, 0.5])
        zoom = np.array([2.0, 3.0])
        winmap = ast.WinMap(
            [0, 0], [1, 1], zoom * [0, 0] + shift, zoom * [1, 1] + shift)
        # arbitrary values chosen so that inbnd_a is NOT < inbnd_b for both
        # axes because MapBox uses the minimum of inbnd_b, inbnd_a for
        # each axis for the lower bound,
        # and the maximum for the upper bound.
        inbnd_a = np.array([-1.2, 3.3])
        inbnd_b = np.array([2.7, 2.2])
        mapbox = ast.MapBox(winmap, inbnd_a, inbnd_b)
        # If maxOutCoord is not specified by the user, it should be set to nout
        self.assertEqual(mapbox.maxOutCoord, winmap.nOut)

        lbndin = np.minimum(inbnd_a, inbnd_b)
        ubndin = np.maximum(inbnd_a, inbnd_b)
        predlbndOut = lbndin * zoom + shift
        predubndOut = ubndin * zoom + shift
        assert_allclose(mapbox.lbndOut, predlbndOut)
        assert_allclose(mapbox.ubndOut, predubndOut)

        # note that mapbox.xl and xu is only partially predictable
        # because any X from the input gives the same Y
        for i in range(2):
            self.assertAlmostEqual(mapbox.xl[i, i], lbndin[i])
            self.assertAlmostEqual(mapbox.xu[i, i], ubndin[i])

        # confirm that order of inbnd_a, inbnd_b doesn't matter
        mapbox2 = ast.MapBox(winmap, inbnd_b, inbnd_a)
        assert_allclose(mapbox2.lbndOut, mapbox.lbndOut)
        assert_allclose(mapbox2.ubndOut, mapbox.ubndOut)

        # the xl and xu need only agree on the diagonal, as above
        for i in range(2):
            self.assertAlmostEqual(mapbox.xl[i, i], mapbox2.xl[i, i])
            self.assertAlmostEqual(mapbox.xu[i, i], mapbox2.xu[i, i])

    def test_MapBoxDifferentAxes(self):
        """Test that the input points have one value for each input axis"""
        for nin, nout in ((3, 1), (3, 2), (2, 3)):
            with self.subTest(nin=nin, nout=nout):
                matrix = np.arange(1, 1 + nin * nout, dtype=float).reshape(nout, nin)
                lbnd = np.zeros(nin)
                ubnd = np.arange(1, 1 + nin, dtype=float)
                mapbox = ast.MapBox(ast.MatrixMap(matrix), lbnd, ubnd)
                self.assertEqual(mapbox.xl.shape, (nout, nin))
                self.assertEqual(mapbox.xu.shape, (nout, nin))
                # All coefficients are positive: the corners give the bounds.
                assert_allclose(mapbox.xl, np.broadcast_to(lbnd, (nout, nin)), atol=1e-7)
                assert_allclose(mapbox.xu, np.broadcast_to(ubnd, (nout, nin)))
                assert_allclose(mapbox.ubndOut, matrix @ ubnd)

    def test_MapBoxInvalidOutCoord(self):
        """Test that output axes start at 1"""
        with self.assertRaises(ValueError):
            ast.MapBox(ast.UnitMap(2), [0, 0], [1, 1], 0, 1)


if __name__ == "__main__":
    unittest.main()
