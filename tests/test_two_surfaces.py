"""Synthetic controls for layer evidence and cross-surface decisions."""
import unittest

import numpy as np
import pandas as pd

from organograph.segmentation import cell_layers as layers, basal_apical, surface_splits
from organograph.segmentation.nucleus_assignment import PatchRegion
from test_bcat_polygons import honeycomb


def column(sheet=True, lateral=0.):
    # Physical z=10 and 18, axial sampling interval 0.5 µm.
    raw = np.array([[8., 8., 10.], [8.+lateral, 8., 18.]])
    basal = pd.DataFrame(dict(cell_id=['outer', 'inner'], valid=True, second_layer_flag=[False, True],
                              depth_ratio=[1., 2.], projection_um=[6., 14.], containing_patch=[5,5],
                              x=raw[:,0], y=8., z=4.))
    apical = dict(nuclei_xyz=raw, projected_xyz=raw+np.array([[0.,0.,14.],[0.,0.,6.]]),
                  distance_um=np.array([14.,6.]), reason=np.array(['hit','hit']),
                  direct=pd.DataFrame(dict(patch_id=[6,6])))
    z = np.arange(60)*.5
    profile = 100+int(sheet)*80*np.exp(-((z-14.)/.8)**2)
    vol = dict(image=np.broadcast_to(profile[:,None,None], (60,20,20)),
               spacing_zyx=np.array([.5,1.,1.]), origin_xyz=np.zeros(3))
    return basal, apical, vol


class TestTwoSurfaces(unittest.TestCase):
    def test_stack_needs_a_sheet_and_opposing_order(self):
        b, a, v = column()
        pairs = layers.classify(layers.layer_pairs(b, a, v))
        self.assertTrue(pairs.likely.iloc[0])
        t = layers.flag_rows(b, pairs)
        self.assertEqual(list(t.partner_id), ['inner','outer'])
        self.assertEqual(list(t.pair_role), ['basal-facing','apical-facing'])
        self.assertTrue(b.second_layer_flag.iloc[1])
        a['distance_um'] = np.array([4.,9.])
        self.assertTrue(layers.layer_pairs(b, a, v).empty)

    def test_flat_field_and_ambiguous_partner(self):
        p = layers.classify(layers.layer_pairs(*column(False)))
        self.assertTrue(p.best.iloc[0])
        self.assertFalse(p.likely.iloc[0])
        q = layers.layer_pairs(*column())
        duplicate = pd.concat([q,q.assign(outer=2)],ignore_index=True)
        ranked = layers.classify(duplicate)
        self.assertEqual(ranked.best.sum(),1)
        self.assertFalse(ranked.likely.any())

    def test_side_by_side_and_missing_projection(self):
        args = column(lateral=6.)
        self.assertTrue(layers.classify(layers.layer_pairs(*args)).empty)
        b, a, v = column()
        b.loc[1, ['x','y','z','projection_um']] = np.nan
        b.loc[1,'valid'] = False
        p = layers.classify(layers.layer_pairs(b,a,v))
        self.assertTrue(p.empty)
        self.assertEqual(layers.flag_rows(b,p).layer_evidence.iloc[1], 'no basal projection')

    def test_geometry_alone_cannot_confirm_a_basal_divider(self):
        b,a,v = column()
        b['protected'] = False
        b['surface_move_um'] = 0.
        b['projection_um'] = [6.,7.]
        a.update(cell_id=b.cell_id,source_row=[1,2])
        b['source_row'] = [1,2]
        refined = dict(a, nuclei=pd.DataFrame(dict(patch_id=[6,9],occupancy=1,margin_um=1.,
                                                    distance_um=[12.,11.],reason='hit')),
                       patches=pd.DataFrame(dict(patch_id=[6,9],boundary_support=.8)),
                       edges=pd.DataFrame(dict(cell_a=[6],cell_b=[9],valid=True,weak=True)),
                       pairs=layers.classify(layers.layer_pairs(b,a,v)))
        refined['projected_xyz'] = np.array([[0.,0.,0.],[4.,0.,0.]])
        ev = basal_apical.Evidence(a,refined,b)
        self.assertFalse(ev.separate(0,1))
        refined['edges']['weak'] = False
        ev = basal_apical.Evidence(a,refined,b)
        self.assertTrue(ev.separate(0,1))
        ev.blocked[0] = True
        self.assertFalse(ev.separate(0,1))

    def test_basal_sole_occupant_without_apical_support(self):
        net = honeycomb()
        a, b, c, d, e = list(net.cells)[:5]
        owner = np.array([a, b, c, d, d, e, -1])
        ids = np.arange(len(owner))
        xyz = np.array([PatchRegion(net,k).center if k >= 0 else [np.nan]*3 for k in owner])
        basal = pd.DataFrame(dict(cell_id=ids, source_row=ids, valid=owner >= 0, protected=False,
                                  projection_um=14., second_layer_flag=True, surface_move_um=0.))
        apical = pd.DataFrame(dict(patch_id=np.full(len(ids), -1), occupancy=0, margin_um=0.,
                                   distance_um=np.nan, reason='miss'))
        src = dict(cell_id=ids, source_row=ids, direct=apical)
        refined = dict(src, nuclei=apical, projected_xyz=xyz, edges=pd.DataFrame(),
                       patches=pd.DataFrame(dict(patch_id=[1], boundary_support=[.3])),
                       pairs=pd.DataFrame(dict(outer=[1], inner=[2], candidate=True, best=True)))
        ev = basal_apical.Evidence(src, refined, basal)
        assigned = np.array([-1, -1, -1, -1, -1, e, -1])
        final, positions, paths, moves = basal_apical.vacancies(net, owner, assigned, xyz, ev)
        np.testing.assert_array_equal(final, [a, -1, -1, -1, -1, e, -1])
        np.testing.assert_array_equal(positions, xyz)
        self.assertTrue(ev.flag.all())
        self.assertFalse(paths)
        self.assertEqual(list(moves.kind), ['Basal sole occupant'])
        self.assertEqual(moves.steps.iloc[0], 0)

    def test_basal_outlines_distinguish_occupancy_from_assignment(self):
        from organograph.plotting.apical_polygons import _classes
        rec = dict(patches=pd.DataFrame(dict(patch_id=[4,8,10,14], occupancy=[1,1,2,0],
                                             vacant=[False,True,False,True])),
                   edges=pd.DataFrame(dict(cell_a=[4,4,8,10], cell_b=[8,10,10,14])))
        groups, a, b = _classes(rec, False, 'assignments')
        np.testing.assert_array_equal(groups, ['Empty','Multiple','Empty / multiple','Empty / multiple'])
        np.testing.assert_array_equal(a, [1,1,1,2])
        np.testing.assert_array_equal(b, [1,2,2,0])
        self.assertEqual(_classes(rec, False, 'all')[0][0], 'Single')

    def test_split_preserves_parent_and_nearest_neighbors(self):
        net = honeycomb(outer_ring=True)
        center = net.geometry.surface.v.mean(axis=0)
        edge, pair = min(net.edges().items(), key=lambda item: np.linalg.norm(
            np.mean([net.xyz[k] for k in item[0]],axis=0)-center))
        pts = np.array([PatchRegion(net,c).center for c in pair])
        merged,info = surface_splits.poly.merge_proposal(net,edge)
        cell = info['cell_a']
        region = PatchRegion(merged,cell)
        cr = surface_splits.cr
        p = cr.CrowdingParameters(min_child_ratio=.32, max_child_q=4.75)
        args,stats = next(cr._candidates(merged,cell,region,pts,np.zeros(2,bool),np.zeros(2),31.,p))
        trial,child,mask,regions,wall = surface_splits.divide(
            merged,cell,args,pts,np.array([cell,cell]),31.,p)
        self.assertEqual(mask.sum(),1)
        self.assertEqual(len(trial.cells),len(net.cells))
        self.assertFalse(surface_splits.poly.crossing_edges(trial))
        self.assertEqual(set(trial.edges()[wall]),{cell,child})
        np.testing.assert_array_equal(regions[0].contains(pts),~mask)

