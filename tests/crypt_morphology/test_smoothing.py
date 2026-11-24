import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from organograph.crypt_morphology import CapBasis, clip_level_set, prepare_boundary_family, surface_moments
from organograph.crypt_morphology.smoothing import BoundarySmoother, clipped_surface_area, resample_loop
from organograph.crypt_morphology.patches import triangle_areas


def fixture(rings=36, sectors=128, irregular=False):
    q,f=CapBasis.build(1).reference_mesh(rings,sectors)
    r,phi=q[:,0]/(np.pi/2),q[:,1]
    if irregular: phi=phi+.18*np.sin(phi)
    v=np.column_stack([r*np.cos(phi),r*np.sin(phi),np.zeros(len(q))])
    ids=np.arange(1+(rings//2)*sectors)
    family=prepare_boundary_family(v,f,ids,max_displacement=.12,collar_width=.35)
    level=r-(.5+.04*np.cos(phi)+.025*np.cos(16*phi))
    raw=clip_level_set(v,f,level)
    return family,level,raw


class SmoothingTests(unittest.TestCase):
    def test_exact_area_without_retriangulation(self):
        family,level,raw=fixture()
        area=clipped_surface_area(level,family.faces,triangle_areas(family.vertices,family.faces))
        self.assertAlmostEqual(area,surface_moments(raw.patch.vertices,raw.patch.faces)[0],places=12)

    def test_smooth_rim_area_and_surface_provenance(self):
        family,level,raw=fixture(irregular=True)
        cut,info=BoundarySmoother(family,.07,.1,1.).smooth(level,raw)
        self.assertLess(info['roughness_after'],.5*info['roughness_before'])
        self.assertLess(abs(info['area_relative_change']),1e-8)
        self.assertLess(info['rim_movement_max_relative'],.1)
        np.testing.assert_allclose(cut.interpolation @ family.vertices,cut.patch.vertices,atol=1e-13)
        self.assertTrue((cut.patch.source_vertex_ids<0).any())

    def test_rigid_and_scale_equivariance(self):
        family,level,raw=fixture(24,64)
        cut,_=BoundarySmoother(family,.07,.1,1.).smooth(level,raw)
        rotation=Rotation.from_rotvec([.4,-.8,.2]).as_matrix();scale=3.7
        v=scale*(family.vertices @ rotation.T)+[4.,-2.,5.]
        moved=prepare_boundary_family(v,family.faces,family.original.source_vertex_ids,max_displacement=.12*scale,collar_width=.35*scale)
        raw2=clip_level_set(v,family.faces,level*scale)
        cut2,_=BoundarySmoother(moved,.07*scale,.1*scale,scale).smooth(level*scale,raw2)
        np.testing.assert_allclose(scale*(cut.patch.vertices @ rotation.T)+[4.,-2.,5.],cut2.patch.vertices,atol=1e-10)

    def test_refinement_convergence_and_nonuniform_spacing(self):
        rims=[]
        for rings,sectors in [(24,64),(48,128),(72,192)]:
            family,level,raw=fixture(rings,sectors,irregular=True)
            cut,_=BoundarySmoother(family,.07,.1,1.).smooth(level,raw)
            # Compare radial shape by physical polar angle, independent of starting vertex.
            rim=cut.patch.vertices[cut.patch.boundary];a=np.mod(np.arctan2(rim[:,1],rim[:,0]),2*np.pi)
            order=np.argsort(a);a=a[order];r=np.linalg.norm(rim[order],axis=1)
            rims.append(np.interp(np.arange(256)*2*np.pi/256,np.r_[a[-1]-2*np.pi,a,a[0]+2*np.pi],np.r_[r[-1],r,r[0]]))
        self.assertLess(np.linalg.norm(rims[2]-rims[1]),np.linalg.norm(rims[1]-rims[0]))
        self.assertLess(np.sqrt(np.mean((rims[2]-rims[1])**2)),.003)

    def test_boundary_triangle_refinement_and_neighbor_constraints(self):
        base, level, _ = fixture(24, 64, irregular=True)
        selected = np.flatnonzero(level <= 0)
        outside = np.flatnonzero((level > 0) & (level < .08))
        family = prepare_boundary_family(base.vertices, base.faces, selected,
            max_displacement=.12, collar_width=.35, forbidden_vertex_ids=outside[:3])
        raw = clip_level_set(family.vertices, family.faces, family.signed_distance)
        smoother = BoundarySmoother(family, .07, .1, 1.)
        self.assertGreater(len(smoother.vertices), len(family.vertices))
        cut, info = smoother.smooth(family.signed_distance, raw)
        self.assertFalse(family.forbidden_faces[cut.patch.source_face_ids].any())
        np.testing.assert_allclose(cut.interpolation @ family.vertices, cut.patch.vertices, atol=1e-13)
        self.assertLess(abs(info['area_relative_change']), 1e-8)


if __name__=='__main__': unittest.main()
