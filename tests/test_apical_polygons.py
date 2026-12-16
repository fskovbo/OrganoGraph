"""Apical polygon scale, exact containment and the optional shared-edge preview."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from test_bcat_polygons import honeycomb, plane
from organograph.segmentation import apical_polygons as ap


def pair():
    # A and B share the vertical side x=0. Only the first nucleus is close.
    return dict(direct=pd.DataFrame(dict(patch_id=[4, 4], margin_um=[.25, 1.1])),
                patches=pd.DataFrame(dict(patch_id=[4, 7], usable=True, weak_edges=0, boundary_support=.9)),
                edges=pd.DataFrame(dict(edge_id=[0], cell_a=7, cell_b=4, weak=False, inferred=False)),
                segments=np.array([[[0., -1., 0.], [0., 1., 0.]]]), segment_edge=np.array([0]))


class ApicalPolygons(unittest.TestCase):
    def test_synthetic_membranes_and_physical_units(self):
        net = honeycomb()
        s = net.geometry.surface
        mesh = SimpleNamespace(v=s.v/2, f=s.f)
        data, index = ap.fit(mesh, 100.+500.*net.evidence)
        self.assertGreater(len(index.regions), 5)
        self.assertIn('truncated by mesh boundary', data['omitted'].reason.values)
        self.assertTrue((data['patches'].loc[data['patches'].usable, 'area_um2'] > 0).all())
        ids = sorted(index.regions)
        points = np.array([index.regions[i].center/2 for i in ids])
        direct = ap.direct_assignment(index, points)
        np.testing.assert_array_equal(direct.patch_id, ids)
        self.assertGreater(np.median(direct.margin_um), 1.)
        self.assertLess(np.median(direct.margin_um), 1.8)
        np.testing.assert_allclose(data['patches'].area_um2.sum(),
                                   s.face_area[data['face_patch'] >= 0].sum()/4)
        edge_lengths = np.linalg.norm(np.diff(data['segments'], axis=1)[:, 0], axis=1)
        lengths = np.bincount(data['segment_edge'], weights=edge_lengths)
        np.testing.assert_allclose(data['edges'].surface_length_um, lengths)

    def test_coincident_hits_overlap_and_wrong_sheet(self):
        net = honeycomb()
        index = ap.PatchIndex(net)
        edge, _ = next((e, c) for e, c in net.edges().items() if len(c) == 2)
        shared = np.mean([net.xyz[j] for j in edge], axis=0)/2
        k = next(iter(index.regions))
        center = index.regions[k].center/2
        direct = ap.direct_assignment(index, [center, center, shared, center+[0., 0., .1]])
        np.testing.assert_array_equal(direct.patch_id, [k, k, -1, -1])
        np.testing.assert_array_equal(direct.hits, [1, 1, 2, 0])
        self.assertTrue(direct.margin_um.iloc[2:].isna().all())

    def test_flat_field_does_not_generate_patches(self):
        mesh = plane(n=20)
        with self.assertRaisesRegex(ValueError, 'Insufficient Bcat'):
            ap.fit(mesh, np.ones(len(mesh.v)))

    def test_only_one_isolated_shared_side_move(self):
        data = pair()
        xyz = np.array([[-.25, 0., 0.], [-1.1, 0., 0.]])
        np.testing.assert_array_equal(ap.boundary_preview(data, xyz), [7, 4])
        np.testing.assert_array_equal(data['direct'].patch_id, [4, 4])
        for option in [dict(width_um=0.), dict(width_um=.2), dict(eligible=[False, True])]:
            np.testing.assert_array_equal(ap.boundary_preview(data, xyz, **option), [4, 4])
        for column in ('weak', 'inferred'):
            altered = dict(data, edges=data['edges'].assign(**{column:True}))
            np.testing.assert_array_equal(ap.boundary_preview(altered, xyz), [4, 4])
        for points in [xyz+[0., .85, 0.], xyz*.35, xyz*2.]:
            np.testing.assert_array_equal(ap.boundary_preview(data, points), [4, 4])
        for owners in ([4, 4, 7], [4, 4, 4], [4, -1, -1]):
            data['direct'] = pd.DataFrame(dict(patch_id=owners, margin_um=[.25, 1.1, 1.]))
            np.testing.assert_array_equal(ap.boundary_preview(data, np.vstack([xyz, [1,0,0]])), owners)

    def test_competing_sources_do_not_claim_the_same_empty_patch(self):
        data = pair()
        data['direct'] = pd.DataFrame(dict(patch_id=[4, 4, 9, 9], margin_um=[.25, 1.1]*2))
        data['patches'].loc[2] = [9, True, 0, .9]
        data['edges'].loc[1] = [1, 9, 7, False, False]
        data['segments'] = np.vstack([data['segments'], data['segments']+[2., 0., 0.]])
        data['segment_edge'] = np.arange(2)
        xyz = np.array([[-.25, 0., 0.], [-1.1, 0., 0.], [2.25, 0., 0.], [3.1, 0., 0.]])
        np.testing.assert_array_equal(ap.boundary_preview(data, xyz), [4, 4, 9, 9])

