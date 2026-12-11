"""Local review must recover weak structure without forcing regular cell shapes."""
import unittest
from dataclasses import replace
import numpy as np
from test_bcat_polygons import honeycomb
from organograph.segmentation.bcat_polygons import merge_proposal,split_proposal,describe_network
from organograph.segmentation.bcat_anomaly import (
    AnomalyParameters,polygon_aspect,diagnose_anomalies,refine_anomalies,ridge_evidence,
)


def central_edge(net):
    return min((e for e,cs in net.edges().items() if len(cs)==2),
        key=lambda e:np.linalg.norm(np.mean([net.xyz[k] for k in e],axis=0)-[16,16,0]))


class TestAnomalyReview(unittest.TestCase):
    def test_area_moments_do_not_depend_on_corner_sampling(self):
        rectangle=np.array([[0,0],[6,0],[6,2],[0,2]])
        resampled=np.array([[0,0],[1,0],[2,0],[6,0],[6,2],[0,2]])
        self.assertAlmostEqual(polygon_aspect(rectangle),3.)
        self.assertAlmostEqual(polygon_aspect(resampled),3.)
        self.assertAlmostEqual(polygon_aspect(rectangle[::-1]),3.)

    def test_local_area_flags_merged_cells_below_absolute_area_limit(self):
        truth=honeycomb();diag=diagnose_anomalies(truth)
        self.assertFalse(diag['cells'].flagged.any())
        broken,detail=merge_proposal(truth,central_edge(truth))
        row=diagnose_anomalies(broken)['cells'].set_index('cell_id').loc[detail['cell_a']]
        self.assertTrue(row.large_area)
        self.assertLess(row.tangent_area_um2,broken.p.max_area_um2)
        self.assertGreater(row.area_ratio,1.8)
        edges=diagnose_anomalies(broken)['edges']
        np.testing.assert_allclose(edges.length_ratio,edges.surface_length_um/edges.neighbor_median_um)

    def test_uniform_positive_field_is_not_a_weak_membrane(self):
        truth=honeycomb();broken,_=merge_proposal(truth,central_edge(truth))
        broken.evidence=np.full_like(broken.evidence,.7)
        after,review=refine_anomalies(broken,AnomalyParameters(rounds=1))
        self.assertEqual(after.cells,broken.cells)
        self.assertFalse(review['proposals'].accepted.any())
        self.assertGreater(review['targets'].tested.sum(),0)

    def test_offcentre_sites_preserve_shared_junctions(self):
        truth=honeycomb();cell=next(c for c,cy in truth.cells.items() if all(len(truth.edges()[tuple(sorted((a,b)))])==2 for a,b in zip(cy,np.roll(cy,-1))))
        cycle=truth.cells[cell];sites=[]
        for i,t in [(0,.2),(3,.8)]:
            a,b=(truth.xyz[k] for k in (cycle[i],cycle[(i+1)%len(cycle)]));sites.append((1-t)*a+t*b)
        trial,detail=split_proposal(truth,cell,0,3,points=sites)
        np.testing.assert_allclose([trial.xyz[k] for k in detail['new_corners']],sites)
        for k in detail['new_corners']:
            self.assertEqual(sum(k in cy for cy in trial.cells.values()),3)

    def test_weak_membrane_recovered_with_positive_scored_evidence(self):
        truth=honeycomb();edge=central_edge(truth);a,b=(truth.xyz[k] for k in edge)
        broken,detail=merge_proposal(truth,edge)
        points=truth.geometry.surface.v;d=b-a;t=np.clip((points-a)@d/(d@d),0,1)
        dist=np.linalg.norm(points-a-t[:,None]*d,axis=1)
        weak=(dist<.8)&(t>.1)&(t<.9)
        broken.evidence=broken.evidence.copy();broken.evidence[weak]*=.5
        recovered,review=refine_anomalies(broken,AnomalyParameters(rounds=1,max_changes_per_round=1))
        accepted=review['proposals'].query('accepted')
        self.assertEqual(len(accepted),1,review['proposals'].reason.value_counts().to_string())
        self.assertEqual(len(recovered.cells),len(truth.cells))
        self.assertTrue((accepted.ridge_contrast>=.04).all())
        self.assertTrue((accepted.improvement>=.5).all())
        self.assertTrue(describe_network(recovered)['cells'].geometry_valid.all())

    def test_short_divider_restores_a_junction_hidden_by_a_long_edge(self):
        truth=honeycomb();edge=central_edge(truth)
        a,b=(truth.xyz[k].copy() for k in edge)
        truth.xyz[edge[0]]=.5*a+.5*b
        truth.evidence=np.zeros_like(truth.evidence)
        points=truth.geometry.surface.v
        for e in truth.edges():
            u,v=(truth.xyz[k] for k in e);d=v-u
            t=np.clip((points-u)@d/(d@d),0,1)
            distance=np.linalg.norm(points-(u+t[:,None]*d),axis=1)
            strength=.5 if e==edge else 1.
            truth.evidence=np.maximum(truth.evidence,strength*np.exp(-distance**2/(2*.3**2)))
        broken,_=merge_proposal(truth,edge)
        recovered,review=refine_anomalies(broken,AnomalyParameters(rounds=1,max_changes_per_round=1))
        accepted=review['proposals'].query('accepted')
        self.assertEqual(len(accepted),1)
        self.assertEqual(len(recovered.cells),len(truth.cells))
        self.assertLess(float(accepted.fitted_length_um.iloc[0]),2.2)
        endpoints=np.array([recovered.xyz[k] for e in recovered.new_edges for k in e])
        expected=np.array([truth.xyz[k] for k in edge])
        error=min(np.linalg.norm(endpoints-expected,axis=1).max(),np.linalg.norm(endpoints-expected[::-1],axis=1).max())
        self.assertLess(error,.4)
        self.assertTrue(describe_network(recovered)['cells'].geometry_valid.all())

    def test_wrong_boundary_is_reconnected_without_adding_a_cell(self):
        truth=honeycomb();merged,info=merge_proposal(truth,central_edge(truth))
        wrong,_=split_proposal(merged,info['cell_a'],0,3)
        recovered,review=refine_anomalies(wrong,AnomalyParameters(rounds=1,max_changes_per_round=1))
        accepted=review['proposals'].query('accepted')
        self.assertEqual(accepted.kind.tolist(),['reconnect'])
        self.assertEqual(len(recovered.cells),len(truth.cells))
        self.assertTrue(describe_network(recovered)['cells'].geometry_valid.all())

    def test_parameter_validation(self):
        for kw in ({'large_area_ratio':.5},{'min_ridge_fraction':2},{'endpoint_fractions':(0,.5)}, {'rounds':0}):
            with self.assertRaises(ValueError):AnomalyParameters(**kw)


if __name__=='__main__':unittest.main()
