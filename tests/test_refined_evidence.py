"""Sub-triangle measurements and explicit unresolved apical boundaries."""
import unittest
from types import SimpleNamespace
import numpy as np

from organograph.projection.dense_bcat import subdivide
from organograph.segmentation import bcat, bcat_polygons as poly, joint_fit
from organograph.segmentation.refined_evidence import RefinedEvidence, PerturbedEvidence
from test_bcat_polygons import plane


class TestField(unittest.TestCase):
    def setUp(self):
        mesh = plane(n=4,step=2.)
        surface = bcat.SurfaceGraph(mesh)
        self.chart = poly.SurfaceGeometry(surface).chart(np.array([3.,3.,0.]),9.)
        self.base = mesh.f
        self.v = mesh.v
        self.f = mesh.f
        for level in range(2):
            self.f,_,_,edge = subdivide(self.f,len(self.v),level,self.base)
            self.v = np.vstack((self.v,self.v[edge].mean(1)))

    def test_exact_on_every_child_including_central_triangle(self):
        chart = self.chart
        values = np.random.default_rng(42).normal(size=len(self.v))
        weights = np.array([.17,.32,.51])
        xy = (np.einsum('j,ijk->ik',weights,self.v[self.f])-chart.origin)@chart.basis
        field = RefinedEvidence(self.base,self.f,values)
        np.testing.assert_allclose(chart.sample(xy,field),values[self.f]@weights,atol=1.e-10)
        self.assertTrue(np.isnan(chart.sample([[20.,20.]],field)[0]))
        with self.assertRaises(ValueError):
            RefinedEvidence(self.base,self.f[::-1],values)

    def test_reversed_face_order(self):
        # Matplotlib orients the triangles regardless of mesh winding.
        field = RefinedEvidence(self.base,self.f,self.v[:,0]+.14*self.v[:,1])
        chart = self.chart
        xy = (self.v-chart.origin)@chart.basis
        tri = chart.triangles.copy()
        chart.triangles = tri[:,[0,2,1]]
        # Simulate the reversed local numbering with matching reversed weights.
        original = chart.barycentric
        def reverse(x):
            f,w = original(x)
            return f,w[:,[0,2,1]]
        chart.barycentric = reverse
        np.testing.assert_allclose(chart.sample(xy,field),field.values,atol=1.e-10)

    def test_small_signal_and_depth_perturbation(self):
        chart = self.chart
        signal = np.zeros(len(self.v))
        signal[-1] = .94
        xy = (self.v[[-1]]-chart.origin)@chart.basis
        field = RefinedEvidence(self.base,self.f,signal)
        change = np.full(len(chart.geometry.surface.v),.18)
        self.assertAlmostEqual(chart.sample(xy,signal[:16])[0],0.)
        self.assertAlmostEqual(chart.sample(xy,field)[0],.94)
        self.assertAlmostEqual(chart.sample(xy,PerturbedEvidence(field,change,True))[0],1.)
        self.assertAlmostEqual(chart.sample(xy,PerturbedEvidence(field,change,False))[0],1.12)

    def test_missing_data_do_not_leak_to_zero_weight_corners(self):
        chart = self.chart
        signal = np.full(len(self.v),np.nan)
        signal[5] = .75
        xy = (self.v[[5,6]]-chart.origin)@chart.basis
        field = RefinedEvidence(self.base,self.f,signal)
        np.testing.assert_allclose(chart.sample(xy,field),[.75,np.nan])

    def test_unresolved_sides_must_be_named(self):
        net = SimpleNamespace(cells={1:(0,1,2)}, cell_shape=lambda c:dict(valid=True),
                              edges=lambda:{(0,1):[1]},edge_line=lambda e:None)
        with self.assertRaises(poly.ChartError):
            joint_fit.validate_geometry(net)
        with self.assertRaises(poly.ChartError):
            joint_fit.validate_geometry(net,boundary={(1,2)})


    def test_require_both_depth_halves_to_support_an_apical_divider(self):
        from organograph.segmentation.surface_splits import confirmed_divider
        ends = np.array([[.5,3.,0.],[5.5,3.,0.]])
        bright = np.exp(-((self.v[:,1]-3.)/.4)**2)
        ridge = RefinedEvidence(self.base,self.f,bright)
        flat = RefinedEvidence(self.base,self.f,np.ones_like(bright))
        self.assertTrue(confirmed_divider(self.chart,ends,[ridge,ridge]))
        self.assertFalse(confirmed_divider(self.chart,ends,[ridge,flat]))
        self.assertFalse(confirmed_divider(self.chart,ends,[flat,ridge]))


    def test_compression_only_shortens_the_selected_profile(self):
        from organograph.segmentation import membrane_alignment as ma
        p = ma.Parameters(step=.1,max_shift=.3,crest_only=True)
        d = np.linspace(-2.,2.,41)
        y = np.tile(np.exp(-(d/.21)**2),(2,1))
        spans = np.full((2,2),.42)
        pos,weight,_ = ma.peaks(y,spans,p,scale=np.array([[.5],[1.]]))
        self.assertAlmostEqual(pos[0],0.)
        self.assertGreater(weight[0],.85)
        self.assertEqual(weight[1],0.)

