"""Synthetic tests for nested surface samples, directional widths and restoration."""
import importlib.util
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter1d

from organograph.projection import dense_bcat as dense, directional_bcat as sig


def square():
    xyz = np.array([[0.,0.,0.],[8.,0.,0.],[8.,8.,0.],[0.,8.,0.]])
    faces = np.array([[0,1,2],[0,2,3]],np.int32)
    return xyz,faces


class TestPaths(unittest.TestCase):
    def test_child_faces_and_interpolation_preserve_locations(self):
        x,f = square()
        base = f.copy()
        mesh = x.copy()
        idx = np.arange(600)%2
        w = np.random.default_rng(42).dirichlet(np.ones(3),len(idx))
        initial = np.einsum('ij,ijk->ik',w,x[f[idx]])
        for i,count in enumerate((9,25)):
            f,ids,a,edges = dense.subdivide(f,len(x),i,base)
            extra = np.einsum('ij,ijk->ik',a,mesh[ids])
            np.testing.assert_allclose(extra,x[edges].mean(1))
            x = np.vstack((x,extra))
            self.assertEqual(len(x),count)
            idx,w = dense.descend(idx,w)
            reconstructed = np.einsum('ij,ijk->ik',w,x[f[idx]])
            np.testing.assert_allclose(initial,reconstructed,atol=1.e-12)
            np.testing.assert_allclose(dense.interpolate(x[:,0],f[idx],w),initial[:,0],atol=1.e-12)

    def test_true_volume_samples_unequal_intervals_and_mask(self):
        z,y,x = np.indices((6,7,9))
        volume = dict(image=(10*z+y+x*x).astype('f'),labels=np.ones_like(z),label_id=1,
                      origin_xyz=np.zeros(3),spacing_zyx=np.array([.6,.25,.25]))
        points = np.zeros((3,2,3,3))
        points[1,:,:,0] = 1.
        points[:,1,:,2] = .6
        points[2] = np.nan
        p = dense.Paths(points,np.array([[1.,1.],[1.,0.],[0.,0.]]),np.array([True,True,False]))
        ids = np.array([[0,1,2],[1,0,2],[0,1,2]])
        w = np.array([[.5,.5,0],[.5,.5,0],[.4,.4,.2]])
        q = p.sample(volume,ids,w)
        np.testing.assert_allclose(q[:2],[[6.5,4.,9.]]*2,atol=1.e-6)
        self.assertTrue(np.isnan(q[2]).all())
        volume['labels'][:]=0
        self.assertTrue(np.isnan(p.sample(volume,ids,w)).all())
        with self.assertRaises(ValueError):
            p.sample(volume,ids,w*2)

    def test_apical_quarter_starts_and_outside(self):
        raw = np.zeros((1,6,3))
        raw[0,:,0] = .5*np.arange(6)
        field = dict(start_joint=np.array([.25]),width_joint=np.array([1.]),mean_joint=np.ones(1))
        p = dense.Paths.apical(raw,field)
        np.testing.assert_allclose(p.points[0,:,:,0],[[.25,.5,.75],[.75,1,1.25]])
        field['start_joint'][:] = 2.
        with self.assertRaises(ValueError):
            dense.Paths.apical(raw,field)

    def test_basal_shortened_track_and_normal_fallback(self):
        field = dict(start=np.ones(2),used_um=np.array([.5,1.]),tracked=np.array([True,False]),
                     partial=np.array([True,False]),mean=np.ones(2))
        tracks = dict(quality=np.ones((2,2)),tangent_offset_xyz_um=np.tile([.3,0.,0.],(2,2,1)))
        p = dense.Paths.basal(np.zeros((2,3)),np.tile([0.,0.,1.],(2,1)),field,tracks)
        np.testing.assert_allclose(p.points[:,0,1,:],[[.3,0.,-1.25],[0.,0.,-1.25]])
        np.testing.assert_array_equal(p.mass,[[1.,0.],[1.,1.]])


class TestDirection(unittest.TestCase):
    def test_width_and_flat_profile(self):
        x = .125*np.arange(-16,17)
        y = np.exp(-.5*(x/.45)**2)
        p = np.column_stack([y,np.ones_like(y)])[None]
        w,contrast = sig.widths(p,.125)
        self.assertAlmostEqual(w[0,0],.45*2.355,delta=.005)
        self.assertTrue(np.isnan(w[0,1]))
        self.assertEqual(contrast[0,1],0)

    def test_anisotropy_rotation_and_inadequate_angular_coverage(self):
        t = np.linspace(0,np.pi,128,endpoint=False)
        angle = .62
        y = np.exp(.22*np.cos(2*(t-angle)))
        values = np.column_stack((y,y,y))
        values[0] = 5.
        coef,cover,_ = sig._fit(t,values,np.ones(len(t)))
        self.assertGreater(cover,.40)
        self.assertAlmostEqual(.5*np.arctan2(coef[2,0],coef[1,0]),angle,delta=.015)
        self.assertLess(sig._fit(t*0,values,np.ones(len(t)))[1],.01)

    def test_regularized_inverse_is_symmetric_and_preserves_constants(self):
        profiles = np.stack((np.ones(17),np.arange(17),np.exp(-.5*(np.arange(-8,9)/1.8)**2)))
        blurry = gaussian_filter1d(profiles,1.4,axis=1)
        change = sig.inverse_update(blurry,.35,.25)
        np.testing.assert_allclose(change[:2],0.,atol=1.e-7)
        self.assertLess(abs(blurry[2,8]+change[2]-1),abs(blurry[2,8]-1))
        np.testing.assert_allclose(sig.inverse_update(profiles[:,::-1],.35,.25),
                                   sig.inverse_update(profiles,.35,.25))
        np.testing.assert_array_equal(sig.inverse_update(profiles,0.,.25),0.)

    def test_independent_switches_and_no_raise_at_missing_sites(self):
        x = np.array([[.3,.5,.1],[.3,.4,.2],[np.nan]*3],dtype='f')
        q = dict(valid=np.array([True,False,False]),arm=np.full(3,.65),
                 fill=np.full(3,.2),persist=np.ones(3),support=np.ones(3))
        y,_ = sig.restore(None,x,q,{},sharpen=False,bridge=False)
        np.testing.assert_equal(y,x[:,0])
        y,_ = sig.restore(None,x,q,{},sharpen=False)
        np.testing.assert_allclose(y,[.45,.3,np.nan])


@unittest.skipUnless(importlib.util.find_spec('numba'),'optional bcat-signal dependency')
class TestTraversal(unittest.TestCase):
    def test_cross_shared_edge_and_stop_at_sheet_boundary(self):
        from organograph.projection.surface_profiles import Profiles
        x,ref = square()
        f = ref.copy()
        for level in range(2):
            f,_,_,e = dense.subdivide(f,len(x),level,ref)
            x = np.vstack((x,x[e].mean(1)))
        # A nearby second sheet has a different signal and must never be sampled.
        xx = np.vstack((x,x+[1.,0.,.01]))
        p = Profiles(np.vstack([ref,ref+len(x)]),xx,np.vstack((f,f+len(x))),
                     np.tile([0.,0.,1.],(len(xx),1)))
        i = np.flatnonzero((x==[4.,4.,0.]).all(1))
        y = p.sample(i,np.array([[[1.,0.,0.]]]),[1.,3.,4.5],xx[:,:1])
        np.testing.assert_allclose(y[0,0,:,:,0],[[3.,1.,np.nan],[5.,7.,np.nan]])
        with self.assertRaises(ValueError):
            p.sample(i+1000,np.ones((1,1,3)),[1.],xx[:,:1])

    def test_arms_alone_do_not_invent_complete_gap(self):
        from organograph.projection.surface_profiles import Profiles
        y,x = np.mgrid[-25:26,-25:26]*.1
        xyz = np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
        a = np.arange(x.size).reshape(x.shape)[:-1,:-1].ravel()
        f = np.vstack((np.stack((a,a+1,a+52),1),np.stack((a,a+52,a+51),1)))
        p = Profiles(f,xyz,f,np.tile([0.,0.,1.],(len(xyz),1)),levels=0)
        images = np.exp(-.5*(xyz[:,0:1]/.32)**2)*np.ones((1,3))
        i = np.array([x.size//2])
        for val,expected in [([.4,.8,0.],True),([0.,0.,0.],False)]:
            images[i] = val
            q = sig.probes(p,images,i)
            self.assertTrue(q['gap'][0])
            self.assertEqual(sig.continuity(images[i],q)[0]>.01,expected)

