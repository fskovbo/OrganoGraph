"""Layer identity, real-volume sampling, exact caps, shared walls and point ownership."""
import unittest
from dataclasses import replace
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from organograph.projection.dense_bcat import Paths
from organograph.segmentation import monolayer as mono


class TestProjection(unittest.TestCase):
    def test_partial_and_masked_paths_match(self):
        image = np.arange(60,dtype=np.uint16).reshape(3,4,5)
        labels = np.ones_like(image)
        labels[1,2,2] = 4
        origin = np.array([4.,7.,3.])
        spacing = np.array([.5,.25,.25])
        vol = dict(image=image,labels=labels,label_id=1,origin_xyz=origin,spacing_zyx=spacing)
        p = np.array([[0,0,0],[4,3,2],[2,2,1],[1.3,1.8,.7],[-.1,1,1],[1.5,2.,1.]])
        xyz = np.broadcast_to(origin+p[:,None,None]*spacing[::-1],(len(p),3,3,3)).copy()
        xyz[0,1] += .11
        xyz[3,1] = np.nan
        xyz[4,2] = origin
        bank = Paths(xyz,np.array([[.35,.65,0],[1.,0,0],[1.,1,1],[0.,0.,0.],[1,1,1],[1,1,1]]),
                     np.array([1,1,1,0,1,1],bool))
        ids = np.array([[i,1,3] for i in range(len(p))]+[[0,1,2],[1,0,3]])
        weights = np.array([[1.,0,0]]*len(p)+[[.35,.35,.30],[.4,.6,0.]])
        a = bank.sample(vol,ids,weights,accelerated=False)
        b = bank.sample(vol,ids,weights)
        np.testing.assert_array_equal(a,b)
        self.assertTrue(np.isnan(b[[2,3,4,5]]).all())
        self.assertTrue(np.isfinite(b[[0,1,-1]]).all())
        np.testing.assert_allclose(b[:,0],b[:,1:].mean(1),equal_nan=True,rtol=1.e-6)
        with self.assertRaises(ValueError):
            bank.sample(vol,ids,np.ones_like(weights))
        with self.assertRaises(ValueError):
            bank.sample(vol,ids.astype(float),weights)
        with self.assertRaises(ValueError):
            bank.sample(dict(vol,spacing_zyx=[.4,.4]),ids,weights)

    def test_random_nonuniform_quadrature(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0,65535,size=(12,13,16),dtype=np.uint16)
        volume = dict(image=image,labels=np.ones_like(image),label_id=1,
                      origin_xyz=np.zeros(3),spacing_zyx=np.ones(3))
        points = rng.uniform(.1,10.6,(24,7,3,3))
        mass = rng.random((24,7))
        mass[:,3:5] = 0.
        bank = Paths(points,mass,np.ones(24,bool))
        ids = rng.integers(0,24,(250,3))
        weights = rng.dirichlet(np.ones(3),size=len(ids))
        np.testing.assert_array_equal(bank.sample(volume,ids,weights),
                                      bank.sample(volume,ids,weights,accelerated=False,batch=11))


class TestMonolayer(unittest.TestCase):
    def test_only_connected_high_vacancies(self):
        z = dict(enumerate(range(24)))
        # Top six positions. The two pairs cannot connect via a low vacancy.
        graph = {k:set() for k in z}
        for a,b in [(18,19),(19,5),(5,20),(20,21),(21,22),(22,23)]:
            graph[a].add(b)
            graph[b].add(a)
        empty = {5,18,19,20,21,22}
        v = mono.vacancy_zones(graph,z,empty).set_index('patch_id')
        self.assertEqual(set(v.index[v.eligible]),{20,21,22})
        self.assertEqual(v.loc[18,'cluster_size'],2)
        self.assertFalse(v.loc[5,'high_z'])
        self.assertNotIn(23,v.index)
        rev = mono.vacancy_zones(graph,{k:100-x for k,x in z.items()},empty,
                                 mono.VacancyPolicy(direction=-1)).set_index('patch_id')
        pd.testing.assert_series_equal(v.eligible,rev.eligible)
        self.assertFalse(mono.vacancy_zones(graph,z,{18}).eligible.any())
        self.assertTrue(mono.vacancy_zones(graph,z,set()).empty)
        with self.assertRaises(ValueError):
            mono.VacancyPolicy(cluster=1)
        with self.assertRaises(ValueError):
            mono.vacancy_zones(graph,{**z,22:np.nan},empty)

    def test_separator_prefers_breaks_and_off_ridge_candidates(self):
        good = dict(support=.75,covered=.8,gap=.1,observed=1.)
        s = mono._separator(good,.9)
        for k,value in [('support',.1),('covered',.2),('gap',.5)]:
            self.assertLess(mono._separator({**good,k:value},.9),s)
        self.assertLess(mono._separator(good,.1),s)
        weak = dict(support=0.,covered=0.,gap=1.,observed=1.)
        self.assertLess(mono._separator(weak,0.),mono._separator(dict(weak,observed=0.),0.))

    def test_role_uses_measured_depth_and_preserves_identity(self):
        t = pd.DataFrame(dict(cell_id=['X','Y','Z'],projection_um=[11.,4.,5.]))
        p = pd.DataFrame(dict(outer=[0],inner=[1],outer_id=['X'],inner_id=['Y'],likely=[True]))
        role,other = mono.layer_roles(t,p)
        np.testing.assert_array_equal(role,['deeper partner','basal partner','unpaired'])
        np.testing.assert_array_equal(other,[1,0,-1])
        with self.assertRaises(ValueError):
            mono.layer_roles(t,pd.concat([p,p]))
        with self.assertRaises(ValueError):
            mono.layer_roles(t,p.assign(inner_id='Z'))
        with self.assertRaises(ValueError):
            mono.layer_roles(t,p.assign(inner=-1,inner_id='Z'))

    def test_cascade_before_imputation(self):
        # A pair at the left, a disputed ordinary occupant in the middle,
        # and a vacancy on the right. Every link must obey the same limit.
        g = object.__new__(mono.Candidates)
        g.graph = {10:{20},20:{10,30},30:{20}}
        g.roles = np.array(['basal partner','deeper partner','unpaired','unpaired'])
        g.valid = np.array([True,False,True,True])
        g.table = pd.DataFrame(dict(valid=[True]*4,projection_um=[5.,12.,6.,5.],
                                    second_layer_flag=[False,True,False,False],
                                    surface_score=[1.,.1,1.,1.],x=0.,y=0.,z=0.))
        g.rows = np.array([0,1,2,2,3,3])
        g.home = np.array([10,10,10,20])
        g.ids = np.array([10,10,10,20,20,30])
        g.hop = np.array([0,0,0,1,0,1])
        g.anchors = np.array([0,1,2,4])
        g.center = np.zeros(6)
        g.margin = np.ones(6)
        g.cloud = np.zeros((6,8))
        g.cloud[:,4] = [0,0,0,4.8,0,5.]
        g.cloud[:,7] = .25*g.cloud[:,4]
        result = g.solve()
        np.testing.assert_array_equal(result.assigned_patch,[10,-1,20,30])
        self.assertEqual(result.status[1],'paired out')
        self.assertEqual(result.shift_um.max(),5.)
        self.assertNotIn(30,g.solve(replace(mono.Matching(),max_shift=4.9)).assigned_patch.to_list())
        self.assertIsNotNone(mono._best_offer(g,3,30))
        g.cloud[-1,4] = 5.01
        self.assertIsNone(mono._best_offer(g,3,30))


try:
    import igl
    from organograph.segmentation import shell_map as sm,cell_caps as cc,cell_geometry as cg,cell_walls as cw
except ModuleNotFoundError as ex:
    if ex.name!='igl':
        raise
    igl = None


def example(rotate=False):
    """Octahedra with a cell at each vertex and a triple junction inside every face."""
    v = np.r_[np.eye(3),-np.eye(3)]
    f = ConvexHull(v).simplices.copy()
    wrong = sm.signed(v,f)<0
    f[wrong] = f[wrong,::-1]
    b = sm.Sheet(5*v,f,v)
    u = Rotation.from_rotvec(np.array([.08,.06,-.13])*rotate).apply(v) if rotate else v
    a = sm.Sheet(2*u,f,u)
    segments,tri,owner,edges = [],[],[],[]
    for k,t in enumerate(f):
        for i,j in zip(t,np.roll(t,-1)):
            x = b.xyz[t].mean(0)
            y = .5*(b.xyz[i]+b.xyz[j])
            # Moving from centroid to edge midpoint, j lies to the left.
            segments.append([x,y])
            owner.append([j,i])
            edges.append(len(edges))
            tri.append(k)
    e = cc.trace(b,a,np.array(segments),np.array(tri),np.array(edges),np.array(owner))
    outer = cc.partition(b,e.basal,e.edges,e.basal_face,e.owners)
    inner = cc.partition(a,e.apical,e.edges,e.apical_face,e.owners)
    mesh = cg.assemble(outer,inner,e,levels=4)
    return b,a,e,outer,inner,mesh


@unittest.skipUnless(igl is not None,'Requires libigl')
class TestShell(unittest.TestCase):
    def test_exact_closure_and_volume(self):
        b,a,e,outer,inner,mesh = example()
        np.testing.assert_allclose(inner.areas()/outer.areas(),.16)
        np.testing.assert_allclose(mesh.volumes(),(4./3)*(125.-8.)/6.)
        cg.validate(mesh,outer,inner,np.arange(6))
        x = b.xyz*.7
        np.testing.assert_array_equal(cg.locate(mesh,x),np.arange(6))
        np.testing.assert_array_equal(cg.locate(mesh,np.zeros((1,3))),[-1])
        gaps,y,face = cg.clearance(mesh,np.arange(6),x)
        self.assertTrue((gaps>0.).all())
        np.testing.assert_allclose(gaps,np.linalg.norm(x-y,axis=1))
        self.assertTrue((face>=mesh.nbasal+mesh.napical).all())
        self.assertTrue((cg.clearance(mesh,np.arange(6),-x)[0]<0.).all())

    def test_different_triangulations_preserve_neighbors(self):
        b,a,e,outer,inner,mesh = example(rotate=True)
        self.assertGreater(len(e.edges),24)
        cg.validate(mesh,outer,inner,np.arange(6))
        np.testing.assert_allclose(outer.areas().sum(),sm.face_area(b.xyz,b.faces).sum())
        np.testing.assert_allclose(inner.areas().sum(),sm.face_area(a.xyz,a.faces).sum())
        s = np.random.default_rng(42).normal(size=(30,3))
        np.testing.assert_allclose(sm.unit(a.directions(a.lift(s))),sm.unit(s),atol=1.e-9)
        with self.assertRaises(ValueError):
            sm.validate(b.rays,b.faces[:,::-1])
        with self.assertRaises(ValueError):
            cc.labels(outer.faces,e.edges,np.zeros_like(e.owners),len(outer.xyz))

    def test_curve_rims_and_collision_detection(self):
        try:
            from igl.copyleft.cgal import remesh_self_intersections
        except ImportError:
            self.skipTest('Needs CGAL-enabled libigl')
        b,a,e,base,apex,mesh = example()
        q = np.zeros((2,len(e.basal),3))
        q[0,:,1] = .05
        cg.reset(mesh,e,q)
        v = mesh.vertices[:len(e.basal)*5].reshape(5,-1,3)
        np.testing.assert_array_equal(v[0],e.basal)
        np.testing.assert_array_equal(v[-1],e.apical)
        self.assertEqual(len(cg.intersections(mesh,target=100)),0)
        v[2,0] = -3*v[2,0]
        self.assertGreater(len(cg.intersections(mesh,target=100)),0)

    def test_distinct_crossings_very_near_a_corner(self):
        _,_,e,outer,inner,mesh = example(rotate=1.e-8)
        d = np.linalg.norm(np.diff(e.basal[e.edges],axis=1)[:,0],axis=1)
        self.assertTrue(0 < d.min() < 1.e-8)
        cg.validate(mesh,outer,inner,np.arange(6))

    def test_physical_cell_extraction(self):
        *_,mesh = example(rotate=True)
        for k,volume in enumerate(mesh.volumes()):
            points,faces = mesh.compact(k)
            self.assertAlmostEqual(sm.volume(points,faces),volume)
            np.testing.assert_array_equal(np.unique(faces),np.arange(len(points)))
        for k in [-1,25]:
            with self.assertRaises(KeyError):
                mesh.compact(k)

    def test_invalid_fits(self):
        with self.assertRaises(ValueError):
            cw.Bend(modes=0)
        with self.assertRaises(ValueError):
            mono.Matching(max_shift=5.1)
