"""Focused matching, depth priority, fixed boundaries and membrane-guided splits."""
import unittest
import tempfile
from pathlib import Path
from dataclasses import asdict
import numpy as np
from test_bcat_polygons import honeycomb
from organograph.segmentation.bcat_polygons import describe_network,merge_proposal,split_proposal
from organograph.segmentation.nucleus_assignment import (
    AssignmentParameters,choose_keeper,_solve_candidates,match_nuclei,save_assignment,load_assignment)


def nuclei_at_centers(net):
    cells=sorted(net.cells);points=np.array([np.mean([net.xyz[k] for k in net.cells[c]],axis=0) for c in cells])
    from scipy.spatial import cKDTree
    ids=cKDTree(net.geometry.surface.v).query(points)[1]
    nuclei=dict(cell_id=np.array(cells),projected_vertex_ids=ids,projection_distance_um=np.full(len(cells),5.))
    correction=dict(original_xyz=points.copy(),corrected_xyz=points.copy())
    return nuclei,correction


class TestNucleusAssignment(unittest.TestCase):
    def test_cache_preserves_missing_coordinates_and_source_ids(self):
        net=honeycomb();nuc,correction=nuclei_at_centers(net);p=AssignmentParameters(refinement_rounds=0)
        nuc['cell_id']=np.r_[[f'{i:04d}' for i in nuc['cell_id']],['0999']]
        nuc['projected_vertex_ids']=np.r_[nuc['projected_vertex_ids'],-1]
        nuc['projection_distance_um']=np.r_[nuc['projection_distance_um'],25.]
        for key in correction:correction[key]=np.r_[correction[key],[[np.nan]*3]]
        data=describe_network(net);result=match_nuclei(net,data,nuc,correction,p)
        with tempfile.TemporaryDirectory() as directory:
            stem=Path(directory)/'assignment';save_assignment(result,stem,dict(parameters=asdict(p)))
            loaded=load_assignment(stem,data)
        np.testing.assert_array_equal(loaded['nuclei'].cell_id,nuc['cell_id'])
        xyz=loaded['nuclei'][['corrected_x','corrected_y','corrected_z']].to_numpy(float)
        np.testing.assert_allclose(xyz,correction['corrected_xyz'],equal_nan=True)
        self.assertTrue(np.isnan(loaded['nuclei'].iloc[-1].depth_ratio))

    def test_depth_band_and_deep_priority(self):
        p=AssignmentParameters();depth=np.array([5.,7.9,8.1]);center=np.array([3.,1.,0.]);deep=np.zeros(3,bool)
        self.assertEqual(choose_keeper([0,1,2],depth,center,deep,p),1)
        deep[1]=True
        self.assertEqual(choose_keeper([0,1,2],depth,center,deep,p),0)

    def test_competing_routes_are_solved_jointly(self):
        routes={(0,10):dict(method='original position',entry_um=0.),
            (0,11):dict(method='neighbor from corrected',entry_um=1.),
            (1,10):dict(method='original position',entry_um=0.)}
        result=_solve_candidates([0,1],[10,11],routes,np.zeros(2,bool),np.array([5.,5.]))
        self.assertEqual({(i,c) for i,c,_ in result},{(0,11),(1,10)})
        result=_solve_candidates([0,1],[10],routes,np.array([False,True]),np.array([7.,5.]))
        self.assertEqual([(i,c) for i,c,_ in result],[(0,10)])

    def test_preferred_keeper_can_move_five_um_without_vacating_source(self):
        net=honeycomb();nuc,correction=nuclei_at_centers(net)
        i,j=[np.flatnonzero(nuc['cell_id']==c)[0] for c in (35,36)]
        # Both nuclei occupy 35. Only the more central one can enter 36
        # at x=15.1, including the 0.1 µm inset beyond the shared edge.
        for points in correction.values():points[[i,j],0]=[10.1,9.4]
        data=describe_network(net)
        def direct(p):
            return match_nuclei(net,data,nuc,correction,p,projection='raw')['snapshots']['assigned']
        previous=direct(AssignmentParameters(refinement_rounds=0,max_entry_um=3.))
        np.testing.assert_array_equal(previous['assigned'][[i,j]],[35,-1])
        p=AssignmentParameters(refinement_rounds=0)
        self.assertEqual(p.depth_tie_um,3.)
        updated=direct(p)
        np.testing.assert_array_equal(updated['assigned'][[i,j]],[36,35])
        self.assertAlmostEqual(updated['positions'][i,0],15.1)
        for points in correction.values():points[i,0]=10.09
        np.testing.assert_array_equal(direct(p)['assigned'][[i,j]],[35,-1])

    def test_restore_original_and_preserve_safe_assignments(self):
        net=honeycomb();nuc,correction=nuclei_at_centers(net)
        c=min(net.cells,key=lambda c:np.linalg.norm(correction['original_xyz'][np.flatnonzero(nuc['cell_id']==c)[0],:2]-[16,16]))
        other=next(cs[0] if cs[1]==c else cs[1] for cs in net.edges().values() if c in cs and len(cs)==2)
        source=np.flatnonzero(nuc['cell_id']==other)[0];target=np.flatnonzero(nuc['cell_id']==c)[0]
        correction['corrected_xyz'][source]=correction['corrected_xyz'][target]+[.4,0,0]
        result=match_nuclei(net,describe_network(net),nuc,correction,AssignmentParameters(refinement_rounds=0))
        table=result['nuclei'];self.assertEqual(table.loc[source,'method'],'original position')
        self.assertEqual(table.loc[source,'assigned_patch'],other)
        self.assertEqual(table.loc[target,'assigned_patch'],c)
        self.assertEqual((table.assigned_patch>=0).sum(),len(nuc['cell_id']))
        np.testing.assert_array_equal(result['final_polygons']['corners'],result['initial_polygons']['corners'])
        raw=match_nuclei(net,describe_network(net),nuc,correction,projection='raw')['nuclei']
        np.testing.assert_array_equal(raw.initial_patch,nuc['cell_id'])
        np.testing.assert_allclose(raw[['input_x','input_y','input_z']],correction['original_xyz'])
        self.assertFalse(raw.method.str.contains('corrected|original position').any())

    def test_deep_extra_does_not_fill_a_nearby_empty_patch(self):
        net=honeycomb();nuc,correction=nuclei_at_centers(net)
        edge=min((e for e,pair in net.edges().items() if len(pair)==2),
                 key=lambda e:np.linalg.norm(net.xyz[e[0]][:2]-[16,16]))
        a,b=net.edges()[edge];i,j=[np.flatnonzero(nuc['cell_id']==c)[0] for c in (a,b)]
        for points in correction.values():points[j]=.4*points[j]+.6*points[i]
        nuc['projection_distance_um'][j]=12.
        result=match_nuclei(net,describe_network(net),nuc,correction)
        self.assertTrue(result['nuclei'].loc[j,'ignored_deep_extra'])
        self.assertFalse(result['nuclei'].loc[j,'unresolved'])
        self.assertEqual(result['nuclei'].loc[j,'assigned_patch'],-1)
        patches=result['patches'].set_index('patch')
        self.assertEqual(patches.loc[b,'assigned_count'],0)
        self.assertEqual(patches.loc[a,'unassigned_inside'],0)
        self.assertEqual(patches.loc[a,'ignored_inside'],1)
        nuc['projection_distance_um'][j]=5.
        ordinary=match_nuclei(net,describe_network(net),nuc,correction)
        self.assertEqual(ordinary['nuclei'].loc[j,'assigned_patch'],b)

    def test_absorb_only_weakly_separated_empty_fragment(self):
        net=honeycomb();nuc,correction=nuclei_at_centers(net)
        i=np.linalg.norm(correction['original_xyz'][:,:2]-[16,16],axis=1).argmin()
        cell=nuc['cell_id'][i];split,detail=split_proposal(net,cell,0,3)
        a,b=[split.xyz[k] for k in detail['new_corners']]
        d=np.cross(b-a,[0,0,1.]);d/=np.linalg.norm(d)
        for points in correction.values():points[i]-=d
        # Disable safe locks to isolate the evidence test, then test locks separately.
        p=AssignmentParameters(safe_margin_um=5.)
        restored=match_nuclei(split,describe_network(split),nuc,correction,p)
        self.assertEqual(len(restored['patches']),len(net.cells))
        self.assertEqual(restored['nuclei'].loc[i,'assigned_patch'],detail['cell_b'])
        self.assertTrue(restored['final_polygons']['edges'].valid.all())
        self.assertEqual(restored['proposals'].query('accepted').kind.tolist(),['empty merge'])
        protected=match_nuclei(split,describe_network(split),nuc,correction)
        self.assertEqual(len(protected['patches']),len(split.cells))
        distance=(net.geometry.surface.v-a)@d
        split.evidence=np.maximum(net.evidence,np.exp(-distance**2/(2*.4**2)))
        strong=match_nuclei(split,describe_network(split),nuc,correction,p)
        self.assertEqual(len(strong['patches']),len(split.cells))
        self.assertFalse(strong['proposals'].accepted.any())

    def test_split_resolves_two_nuclei_but_flat_signal_does_not(self):
        truth=honeycomb();nuc,correction=nuclei_at_centers(truth)
        candidates=[(np.linalg.norm(np.mean([truth.xyz[k] for k in e],axis=0)[:2]-[16,16]),e)
            for e,cells in truth.edges().items() if len(cells)==2 and all(len(truth.cells[c])==6 for c in cells)]
        edge=min(candidates)[1];broken,detail=merge_proposal(truth,edge)
        data=describe_network(broken)
        result=match_nuclei(broken,data,nuc,correction,AssignmentParameters(refinement_rounds=1,max_changes=1))
        self.assertTrue(result['proposals'].accepted.any(),result['proposals'].to_string())
        accepted=result['proposals'].query('accepted')
        self.assertEqual(accepted.iloc[0]['kind'],'split')
        self.assertEqual(len(result['final_polygons']['cells']),len(truth.cells))
        self.assertEqual((result['nuclei'].assigned_patch>=0).sum(),len(nuc['cell_id']))
        # Locked neighbours keep their source corner coordinates exactly.
        before=dict(zip(data['corner_ids'],data['corners']))
        after=dict(zip(result['final_polygons']['corner_ids'],result['final_polygons']['corners']))
        for c in result['locked_cells']:
            for k in data['cycles'][int(c)]:np.testing.assert_array_equal(before[k],after[k])
        # Force the first search to miss the membrane and verify that the
        # finer shape review recovers it without needing a second global fit.
        p=AssignmentParameters(min_ridge_contrast=1.1,refinement_rounds=1)
        review=match_nuclei(broken,data,nuc,correction,p)
        self.assertEqual(review['proposals'].query('accepted').kind.tolist(),['shape split'])
        self.assertEqual((review['nuclei'].assigned_patch>=0).sum(),len(nuc['cell_id']))
        broken.evidence=np.ones_like(broken.evidence)*.5
        flat=match_nuclei(broken,describe_network(broken),nuc,correction,AssignmentParameters(refinement_rounds=1,max_changes=1))
        self.assertFalse(flat['proposals'].accepted.any())


if __name__=='__main__':unittest.main()
