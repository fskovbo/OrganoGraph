"""Synthetic checks of the local rules independent of study files."""
import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd

from organograph.segmentation import apical_matching as am
from organograph.segmentation.monolayer import narrow_join


class TestApicalMatching(unittest.TestCase):
    def test_strong_narrow_contact(self):
        self.assertTrue(narrow_join(.8,35,36,5.4,.61))
        self.assertFalse(narrow_join(.8,35,36,5.4,.18))
        self.assertFalse(narrow_join(.8,35,2,5.4,.61))
        self.assertFalse(narrow_join(5.,35,36,5.4,.61))

    def test_screen(self):
        q = pd.DataFrame(dict(sides=6,area_um2=[12.,2.,12.,12.,12.],
                q=[3.9,3.8,5.8,4.,4.],relative_area=1.,support=.6,
                coverage=[.9,.9,.9,.2,.9],ridge_fraction=.55,
                observed=[1.,1.,1.,1.,.4],weak_fraction=.15))
        self.assertEqual(list(am.accepted(q)),['fitted','small','irregular','weak','incomplete'])

    def test_reserve_and_contacts(self):
        b = pd.DataFrame(dict(sides=6,regularity=.9,projected_area=20.,mapped_q=4.),index=[11,12,13])
        a = pd.DataFrame(dict(sides=6,regularity=[.53,.91,.95],area_um2=20.,
                              reason=['fitted','fitted','weak']),index=[1,2,3])
        bg = am.adjacency(b.index,[(11,12)])
        ag = am.adjacency(a.index,[(2,3)])
        d = np.where(np.eye(3),.4,18.)
        def solve(strict):
            return am.secure(b,a,bg,ag,np.diag([.8,.85,.85]),d,d,strict=strict)
        strict = solve(True)
        self.assertEqual(strict.basal.tolist(),[12])
        loose = solve(False)
        self.assertEqual(loose.basal.tolist(),[12,11])
        self.assertEqual(loose.apical.tolist(),[2,1])
        self.assertEqual(loose.conflicts.tolist(),[0,1])
        self.assertTrue(loose.basal.is_unique and loose.apical.is_unique)

    def test_stretched_polygon_requires_real_overlap(self):
        b = pd.DataFrame(dict(sides=6,regularity=.9,projected_area=20.,mapped_q=12.),index=[101])
        a = pd.DataFrame(dict(sides=6,regularity=.8,area_um2=20.,reason='fitted'),index=[1])
        def solve(common,adaptive):
            return am.secure(b,a,{101:set()},{1:set()},np.array([[common]]),np.array([[12.]]),
                             np.ones((1,1)),strict=False,adaptive=adaptive)
        self.assertTrue(solve(.35,False).empty)
        self.assertEqual(solve(.35,True).basal.tolist(),[101])
        self.assertTrue(solve(0.,True).empty)

    def test_provisional_ids_are_separate(self):
        b = pd.DataFrame(index=[1,2,3])
        a = pd.DataFrame(dict(reason=['fitted','weak','fitted']),index=[11,12,13])
        links = pd.DataFrame(dict(apical=[11],basal=[2],phase=[1]))
        d = np.array([[0.,2.,9.],[8.,1.,.2],[1.,2.,5.]])
        result = am.pair_remaining(b,a,links,np.zeros_like(d),d,np.full_like(d,np.nan))
        self.assertEqual(result.apical.tolist(),[11,13])
        self.assertEqual(result.basal.tolist(),[2,3])
        self.assertEqual(result.phase.tolist(),[1,5])
        self.assertEqual(len(am.pair_remaining(b,a,result,d,d,d)),2)

    def test_reserved_area_and_seam(self):
        from organograph.segmentation import shell_map as sm
        xyz = np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
        faces = np.array([[0,1,2],[0,2,3]])
        original = SimpleNamespace(xyz=xyz,faces=faces,patch=np.array([9,-1]))
        cuts = {(0,2):[.5,.5,0.],(0,3):[0.,.5,0.]}
        result = am.split_faces(original,[(np.array([1]),np.array([[4,5,5]]),cuts)])
        area = sm.face_area(result.xyz,result.faces)
        self.assertTrue((area>0.).all())
        self.assertAlmostEqual(area.sum(),1.)
        self.assertAlmostEqual(area[result.patch==9].sum(),.5)
        self.assertAlmostEqual(area[result.patch==4].sum(),.125)
        self.assertAlmostEqual(area[result.patch==5].sum(),.375)
        with self.assertRaises(ValueError):
            am.split_faces(original,[(np.array([0]),np.array([[4,5,5]]),cuts)])

    def test_priority_cores(self):
        from scipy.sparse import csr_matrix
        graph = csr_matrix(np.eye(5,k=1)+np.eye(5,k=-1))
        cost = np.array([[0.,1.,2.,3.,4.],[4.,3.,2.,1.,0.]])
        a = am.grow(graph,cost,np.array([0,4]))
        np.testing.assert_array_equal(a,[0,0,0,1,1])
        with self.assertRaises(ValueError):
            am.grow(graph,cost,[0,0])
