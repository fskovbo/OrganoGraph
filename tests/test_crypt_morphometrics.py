import unittest
import numpy as np
from organograph.crypt_morphology.morphometrics import FEATURES, mesh_morphometrics, transform_features
from organograph.crypt_morphology.basis import CapBasis


def cap(rings=32, sectors=128, scale=(1., 1., 1.)):
    q, f = CapBasis.build(4).reference_mesh(rings, sectors)
    v = np.column_stack([np.sin(q[:, 0])*np.cos(q[:, 1]), np.sin(q[:, 0])*np.sin(q[:, 1]), np.cos(q[:, 0])])*scale
    return v, f, np.arange(len(v)-sectors, len(v))


def concave_prism():
    xy = np.array([[0,0],[3,0],[3,3],[2,3],[2,1],[1,1],[1,3],[0,3]], float)
    v = np.vstack([np.column_stack([xy, np.zeros(8)]), np.column_stack([xy, np.full(8, 2.)])])
    faces = []
    for a in range(8):
        b = (a+1) % 8;faces.extend([[a,b,a+8],[b,b+8,a+8]])
    top = np.array([[0,1,4],[0,4,5],[1,2,3],[1,3,4],[0,5,7],[5,6,7]])
    return v, np.vstack([faces, top+8]), np.arange(8)


class MorphometricTests(unittest.TestCase):
    def test_hemisphere_reference_and_five_features(self):
        values, info = mesh_morphometrics(*cap(48, 192, (3.,3.,3.)))
        self.assertEqual(set(values), set(FEATURES));self.assertEqual(len(values), 5)
        self.assertEqual(info['closure_error'], '')
        self.assertAlmostEqual(info['surface_area']/(18*np.pi), 1, delta=.001)
        self.assertAlmostEqual(info['enclosed_volume']/(18*np.pi), 1, delta=.001)
        for key in ['hemisphere_compactness', 'relative_opening_size', 'elongation']:
            self.assertAlmostEqual(values[key], 1., delta=.002)
        self.assertAlmostEqual(values['flatness'], .5, delta=.002)
        self.assertAlmostEqual(values['transverse_rms_size'], 3*np.sqrt(5/12), delta=.002)

    def test_rigid_motion_scale_winding_and_normalization(self):
        v, f, b = cap(scale=(1.,.8,1.4));v[b,2] += .08*np.sin(np.arange(len(b))*2*np.pi/len(b))**2
        a, d = mesh_morphometrics(v, f, b)
        q = np.linalg.qr(np.random.default_rng(3).normal(size=(3,3)))[0]
        c, e = mesh_morphometrics(7*v@q+[300.,900.,-200.], f[:,::-1], np.roll(b[::-1],23))
        self.assertEqual(e['closure_error'], '')
        for key in FEATURES:
            np.testing.assert_allclose(c[key], a[key]*(7 if key=='transverse_rms_size' else 1), rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(e['enclosed_volume'], d['enclosed_volume']*343, rtol=1e-8)
        normal, _ = mesh_morphometrics(v, f, b, normalize_size=True)
        np.testing.assert_allclose(normal['transverse_rms_size'], a['transverse_rms_size']/d['rms_radius'])

    def test_concave_opening_volume_and_order(self):
        v, f, b = concave_prism();values, info = mesh_morphometrics(v, f, b)
        self.assertEqual(info['closure_method'], 'projected_ear_triangulation')
        self.assertAlmostEqual(info['opening_area'], 7., places=10)
        self.assertAlmostEqual(info['enclosed_volume'], 14., places=10)
        # Nonplanar concave closure remains deterministic under pose/order.
        v[b,2] = [.1,.2,-.1,.05,.4,.3,.15,-.05]
        a, d = mesh_morphometrics(v, f, b)
        q = np.linalg.qr(np.random.default_rng(13).normal(size=(3,3)))[0]
        c, e = mesh_morphometrics(v@q+10, f, np.roll(b[::-1],3))
        self.assertEqual(d['closure_error'], '');self.assertEqual(e['closure_error'], '')
        np.testing.assert_allclose(list(a.values()), list(c.values()), rtol=1e-8)

    def test_invalid_closure_is_explicit(self):
        v, f, b = cap();b=b.copy();b[[0,20]]=b[[20,0]]
        a, d = mesh_morphometrics(v, f, b)
        self.assertTrue(d['closure_error'])
        self.assertTrue(np.isnan(a['hemisphere_compactness']))
        self.assertTrue(np.isnan(a['relative_opening_size']))
        self.assertTrue(np.isfinite(a['transverse_rms_size']))

    def test_refinement(self):
        a, _ = mesh_morphometrics(*cap(24,96));b, _ = mesh_morphometrics(*cap(48,192))
        np.testing.assert_allclose(list(a.values()), list(b.values()), rtol=.003)

    def test_retired_descriptors_rejected(self):
        with self.assertRaisesRegex(ValueError, 'retired'):
            transform_features(np.ones((2,1)), ['depth_spread'])

if __name__=='__main__':unittest.main()
