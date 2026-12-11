"""Scientific invariants and recovery on synthetic membrane fields."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from organograph.segmentation.bcat import (
    SurfaceGraph, FitParameters, fit_bcat_surface, boundary_network,
    partition_components, subdivided_voronoi_fallback, hybrid_partition,
)


def plane(n=51, step=.6):
    y,x=np.indices((n,n)); v=np.column_stack([x.ravel()*step,y.ravel()*step,np.zeros(n*n)])
    a=(y[:-1,:-1]*n+x[:-1,:-1]).ravel()
    f=np.concatenate([np.column_stack([a,a+1,a+n+1]),np.column_stack([a,a+n+1,a+n])])
    return SimpleNamespace(v=v,f=f)


def synthetic(mesh):
    seeds=np.array([(x+(3 if j%2 else 0),y) for j,y in enumerate(np.arange(-3,36,5.2)) for x in np.arange(-3,36,6)])
    distance,indices=cKDTree(seeds).query(mesh.v[:,:2],k=2)
    separation=np.linalg.norm(seeds[indices[:,0]]-seeds[indices[:,1]],axis=1)
    wall_distance=(distance[:,1]**2-distance[:,0]**2)/(2*separation)
    raw=100+900*np.exp(-wall_distance**2/(2*.4**2))
    fields=dict(original_mean=raw,equalized=raw.copy(),local_low=np.full(len(raw),100.),
                local_high=np.full(len(raw),650.),local_median=np.full(len(raw),150.),gain=np.ones(len(raw)))
    return fields,indices[:,0]


class TestBcatSegmentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh=plane(); cls.fields,cls.baseline=synthetic(cls.mesh)
        cls.fit=fit_bcat_surface(cls.mesh,cls.fields,cls.baseline)

    def test_recovers_membranes_and_shared_junctions(self):
        fit=self.fit
        self.assertGreater(len(fit['network']['corners']),20)
        self.assertGreater(fit['patches'].accepted.sum(),10)
        self.assertGreater(fit['patches'].boundary_support.median(),.7)
        self.assertTrue(np.all(np.diff([r['energy'] for r in fit['refinement']]) <= 1e-8))
        self.assertGreater(sum(r['moves'] for r in fit['refinement']),0)
        self.assertTrue(np.all(fit['network']['length']>0))
        self.assertTrue(np.all(fit['network']['pairs'][:,0]<fit['network']['pairs'][:,1]))
        # Shared boundary adjacency has no self loops and all geometric patches connect.
        comp,_=partition_components(fit['surface'],fit['fitted'])
        for k in np.unique(fit['fitted']):
            self.assertEqual(len(np.unique(comp[fit['fitted']==k])),1)
        self.assertAlmostEqual(fit['patches'].area_um2.sum(),fit['surface'].face_area.sum())

    def test_flat_and_missing_signal_return_exact_baseline(self):
        for value in (0.,100.,np.nan):
            fields={k:v.copy() for k,v in self.fields.items()}
            for k in ('original_mean','equalized','local_low','local_high','local_median'): fields[k][:]=value
            with self.subTest(value=value):
                fit=fit_bcat_surface(self.mesh,fields,self.baseline)
                np.testing.assert_array_equal(fit['hybrid']['labels'],self.baseline)
                self.assertEqual(len(fit['hybrid']['accepted_patches']),0)
                self.assertTrue((fit['hybrid']['provenance']==0).all())

    def test_pure_noise_is_not_rescued_by_gain(self):
        rng=np.random.default_rng(42); raw=100+rng.normal(0,4,len(self.mesh.v))
        fields=dict(original_mean=raw,equalized=85+8*(raw-85),local_low=np.full(len(raw),85.),
                    local_high=np.full(len(raw),105.),local_median=np.full(len(raw),100.),gain=np.full(len(raw),8.))
        fit=fit_bcat_surface(self.mesh,fields,self.baseline)
        self.assertEqual(len(fit['hybrid']['accepted_patches']),0)

    def test_missing_region_falls_back_and_inputs_do_not_change(self):
        fields={k:v.copy() for k,v in self.fields.items()}
        missing=self.mesh.v[:,0]>20
        fields['original_mean'][missing]=np.nan; fields['equalized'][missing]=np.nan
        before={k:v.copy() for k,v in fields.items()}
        fit=fit_bcat_surface(self.mesh,fields,self.baseline)
        for k in fields: np.testing.assert_array_equal(fields[k],before[k])
        deep=self.mesh.v[:,0]>24
        np.testing.assert_array_equal(fit['hybrid']['origin_labels'][deep],self.baseline[deep])
        self.assertTrue(np.all(fit['hybrid']['labels']>=0))

    def test_candidate_fit_independent_of_fallback_nuclei(self):
        changed=self.baseline.max()-self.baseline
        fit=fit_bcat_surface(self.mesh,self.fields,changed)
        np.testing.assert_array_equal(fit['fitted'],self.fit['fitted'])
        np.testing.assert_array_equal(fit['seeds'],self.fit['seeds'])

    def test_original_voronoi_preserved_at_original_vertices(self):
        coarse=plane(5,2.)
        f=coarse.f; edges=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
        target=SimpleNamespace(v=np.concatenate([coarse.v,coarse.v[edges].mean(axis=1)]))
        labels,info=subdivided_voronoi_fallback(coarse,target,np.array([0,len(coarse.v)-1]))
        np.testing.assert_array_equal(labels[:len(coarse.v)],info['original_owner'])
        self.assertEqual(info['max_mapping_error_um'],0.)
        target.v[-1]+=1.
        with self.assertRaises(ValueError): subdivided_voronoi_fallback(coarse,target,np.array([0]))

    def test_corner_only_contact_not_an_edge(self):
        mesh=SimpleNamespace(v=np.array([[0,0,0],[1,0,0],[0,1,0]],float),f=np.array([[0,1,2]]))
        surface=SurfaceGraph(mesh); network=boundary_network(surface,np.array([0,1,2]))
        self.assertEqual(len(network['corners']),1)
        self.assertEqual(len(network['edges']),3)
        self.assertAlmostEqual(surface.area.sum(),.5)

    def test_invalid_parameters(self):
        for kwargs in ({'smoothing_um':0},{'min_area_um2':100,'max_area_um2':10},
                       {'confidence_threshold':1.5},{'refinement_passes':2.2}):
            with self.assertRaises(ValueError): FitParameters(**kwargs)


if __name__=='__main__': unittest.main()
