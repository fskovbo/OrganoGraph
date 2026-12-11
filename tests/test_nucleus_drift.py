"""Focused checks for translation direction, known drift and abstention."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import gaussian_filter,shift
from organograph.projection.nucleus_drift import DriftParameters,match_translation,correct_nucleus_projections


class TestNucleusDrift(unittest.TestCase):
    def test_translation_sign(self):
        a=gaussian_filter(np.random.default_rng(42).normal(size=(45,45)),1.)
        delta,score=match_translation(a,shift(a,(0,1),order=1),np.zeros(2),DriftParameters())
        np.testing.assert_allclose(delta,[.5,0]);self.assertGreater(score['correlation'],.99)

    def test_depth_transport_and_blank_abstention(self):
        side=65;y,x=np.indices((side,side));v=np.c_[x.ravel()*.5,y.ravel()*.5,np.zeros(side*side)]
        a=np.arange(side*side).reshape(side,side)[:-1,:-1].ravel()
        f=np.r_[np.c_[a,a+1,a+side+1],np.c_[a,a+side+1,a+side]]
        mesh=SimpleNamespace(v=v,f=f);offsets=np.arange(0,20.25,.25)
        normals=np.tile([0.,0.,1.],(len(v),1));xx=v[:,0,None]-.25*offsets;yy=v[:,1,None]
        profiles=100+300*(np.exp(-((xx-14)/.7)**2)+np.exp(-((xx-19)/.9)**2)
            +np.exp(-((yy-15)/.6)**2)+.5*np.exp(-((xx+yy-34)/.8)**2))
        ids=np.array([(side//2)*side+side//2]);nuc=v[ids]-[0,0,10.]
        # Track in either depth direction, including shifts beyond the old 2 µm
        # cap and nuclei whose initial vertex was assigned by duplicate handling.
        for depth,dx in [(2.,.5),(10.,-1.5),(14.,-2.5)]:
            with self.subTest(depth=depth):
                r=correct_nucleus_projections(mesh,profiles,offsets,normals,v[ids]-[0,0,depth],ids,
                    duplicate_reassigned=np.array([True]))
                self.assertTrue(r['changed'][0],r['reason'])
                np.testing.assert_allclose(r['corrected_xyz'][0]-r['original_xyz'][0],[dx,0,0],atol=.25)
                np.testing.assert_allclose(r['path_xyz'][0,:,2],0)
        # A locally distorted normal invalidates a few pixels, not the whole
        # neighbourhood: enough undistorted texture still identifies the drift.
        distorted=normals.copy();distorted[(side//2+2)*side+side//2+2]=[.8,0,.6]
        partial=correct_nucleus_projections(mesh,profiles,offsets,distorted,nuc,ids)
        self.assertTrue(partial['changed'][0],partial['reason'])
        np.testing.assert_allclose(partial['corrected_xyz'][0]-v[ids[0]],[-1.5,0,0],atol=.25)
        blank=correct_nucleus_projections(mesh,np.full_like(profiles,100),offsets,normals,nuc,ids)
        self.assertFalse(blank['changed'].any())
        np.testing.assert_array_equal(blank['corrected_xyz'],blank['original_xyz'])

    def test_unobserved_match_has_no_confidence(self):
        empty=np.full((45,45),np.nan)
        _,score=match_translation(empty,empty,np.zeros(2),DriftParameters())
        self.assertEqual(score['margin'],0)
        self.assertFalse(np.isfinite(score['correlation']))


if __name__=='__main__':unittest.main()
