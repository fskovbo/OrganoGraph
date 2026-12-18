"""Synthetic 3D controls without the study TIFFs."""
import unittest
import numpy as np
import pandas as pd

from organograph.projection import interior_tracking as it, interior_membranes as im
from organograph.segmentation import interior_evidence as ev


def synthetic(fn):
    dz,dy,dx = .5,.25,.25
    z,y,x = np.meshgrid(np.arange(-9.,9.1,dz),np.arange(-7.,7.1,dy),
                        np.arange(-7.,7.1,dx),indexing='ij')
    image = 900.+1600.*fn(x,y,z)
    return dict(image=image.astype('f'),origin_xyz=np.array([-7.,-7.,-9.]),
                spacing_zyx=np.array([dz,dy,dx]))


def interface(volume):
    u = np.array([[0.,0.,1.]])
    out = im.planes(volume,np.zeros((1,3)),u,np.ones(1,bool))
    out.pop('point')
    out.pop('normal')
    return pd.DataFrame(out).assign(basal_um=8.,apical_um=8.)


class TestInterior(unittest.TestCase):
    def test_xyz_spacing_and_missing(self):
        vol = synthetic(lambda x,y,z:.1*x+.2*y+.3*z)
        result = it.sample(vol,np.array([[1.,2.,.25],[0.,0.,10.]]))
        self.assertAlmostEqual(result[0],900+1600*.575)
        self.assertTrue(np.isnan(result[1]))

    def test_tilt_and_lateral_control(self):
        for slope in (0.,.42):
            vol = synthetic(lambda x,y,z:np.exp(-((z-slope*x)/.48)**2))
            self.assertTrue(ev.transverse(interface(vol)).item())
        lateral = synthetic(lambda x,y,z:np.exp(-((x+.08*z)/.5)**2))
        self.assertFalse(ev.transverse(interface(lateral)).item())
        flat = synthetic(lambda x,y,z:z*0)
        self.assertFalse(ev.transverse(interface(flat)).item())
        gradient = synthetic(lambda x,y,z:.05*z)
        self.assertFalse(ev.transverse(interface(gradient)).item())

    def test_cylinder_barrier_and_detour(self):
        plane = synthetic(lambda x,y,z:np.exp(-(z/.45)**2))
        opening = synthetic(lambda x,y,z:np.exp(-(z/.45)**2)*(x<1.6))
        x = np.array([[0.,0.,-5.]])
        for vol,closed in [(plane,True),(opening,False)]:
            p = it.barrier(vol,x,-x)
            self.assertEqual(p['peak'].max()>.4,closed)
            np.testing.assert_allclose(p['path'][:,0],x)
            self.assertTrue((np.diff(p['peak'],axis=1)>=0.).all())

    def test_tracks_anchor_and_taper(self):
        x = np.zeros((1,3))
        b = np.array([[0.,0.,-6.]])
        a = np.array([[[0.,0.,0.],[0.,0.,6.]]])
        z,ref,valid,extent = it.columns(x,b,a,step=.5)
        v = synthetic(lambda x,y,z:np.exp(-((x-.8)/.45)**2))
        axes,paths = it.track(v,z,ref,valid,extent)
        for path in paths.values():
            np.testing.assert_allclose(path[:,[0,12,-1]],ref[:,[0,12,-1]])
        self.assertTrue(np.isfinite(axes).all())
        widths = np.ones((*valid.shape,16))*3.
        widths[:,20:] = 1.4
        contrast = np.ones_like(widths)
        taper = im.taper(widths,contrast,z,valid)
        self.assertEqual(taper['narrow'][0,22],8)
        widths[:,20:,8:] = 4.6
        self.assertEqual(im.taper(widths,contrast,z,valid)['narrow'].max(),0)
        contrast[:] = 0.
        self.assertEqual(im.taper(widths,contrast,z,valid)['rays'].max(),0)

    def test_lateral_crest(self):
        z = np.linspace(-7.,7.,32)
        paths = np.stack([np.column_stack((np.full_like(z,s),np.zeros_like(z),z)) for s in (-2.,2.)])
        for fn,detected in [(lambda x,y,z:np.exp(-(x/.45)**2),True),
                            (lambda x,y,z:np.exp(-(z/.45)**2),False)]:
            d = it.divider(synthetic(fn),paths,np.ones((2,len(z)),bool),np.array([0]),np.array([1]))
            scores = it.divider_stats(d['depth'],d['valid'],d['crest'])
            self.assertEqual(scores['to_apex_um'].item()>4.,detected)

    def test_gap_cannot_join_separate_dividers(self):
        depth = np.arange(32)*.45
        valid = np.ones((1,len(depth)),bool)
        score = valid.astype(float)
        score[:,7:14] = 0.
        a = it.divider_stats(depth,valid,score)
        self.assertLess(a['to_apex_um'].item(),4.)
        self.assertGreater(a['continuous_um'].item(),4.)
        score[:,7:13] = 1.
        self.assertGreater(it.divider_stats(depth,valid,score)['to_apex_um'].item(),4.)

    def test_connected_sheets(self):
        pts = np.array([[0.,0.,0.],[1.,0.,0.],[.5,0.,1.4]])
        groups = im.components(pts,np.tile([0.,0.,1.],(3,1)))
        self.assertEqual(groups[0],groups[1])
        self.assertNotEqual(groups[1],groups[2])

    def test_crowding_is_insufficient(self):
        t = pd.DataFrame(dict(cell_id=['outer','inner'],assigned_patch=[12,-1],artificial=False,
                              crowded=True,second_layer_flag=[False,True]))
        d = pd.DataFrame(dict(i=[0],j=1,quality=1.,method='pair',stronger=False,layer=False,
                              transverse=False,reproduced=False,regional=False,side_crossing=False,end=False,to_apical=True))
        flags = ev.flags(t,d)
        self.assertFalse(flags.layer.any() or flags.end_only.any())
        self.assertTrue(flags.flag.eq('crowding only').all())
        d['layer'] = True
        flags = ev.flags(t,d)
        self.assertTrue(flags.layer.all())
        self.assertEqual(flags.partners.tolist(),['inner','outer'])
        self.assertEqual(flags.assigned_patch.tolist(),[12,-1])
