"""Area, mask and physical-scale checks of the lumen smoothing step."""
import numpy as np
import pytest
from scipy.spatial import ConvexHull

from organograph.mesh.surface_fairing import smooth_surface, projected_area_ratio, patch_areas


def sphere(n=600):
    seq = np.arange(n)
    z = 2*(seq+.5)/n-1.
    theta = seq*(np.sqrt(5)-1)*np.pi
    r = np.sqrt(1-z*z)
    v = np.stack((r*np.cos(theta),r*np.sin(theta),z),axis=1)*3.
    f = ConvexHull(v).simplices.copy()
    a,b,c = v[f].transpose(1,0,2)
    flip = (np.cross(b-a,c-a)*a).sum(1)<0
    f[flip] = f[flip,::-1]
    return v,f


def test_compensation_keeps_curved_wall_and_suppresses_fine_noise():
    v,f = sphere()
    noise = np.random.default_rng(42).normal(0.,.04,len(v))
    raw = v*(1.+noise[:,None])
    result,guide = smooth_surface(raw,f,1.3,return_guide=True)
    radii = np.linalg.norm(result,axis=1)
    assert radii.std()<np.std(3*noise)/2
    assert abs(radii.mean()-3.) < abs(np.linalg.norm(guide,axis=1).mean()-3.)
    assert projected_area_ratio(raw,result,f).min()>0


def test_fairing_uses_physical_units_and_is_rotation_invariant():
    v,f = sphere(220)
    before = v.copy()
    x = smooth_surface(v,f,.9)
    q = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    offset = np.array([27.,-2.,10.])
    rotated = smooth_surface(2*v@q+offset,f,1.8)
    np.testing.assert_allclose(rotated,2*x@q+offset,atol=1.e-9)
    np.testing.assert_allclose(smooth_surface(v,f[:,::-1],.9),x,atol=1.e-9)
    np.testing.assert_array_equal(v,before)
    np.testing.assert_array_equal(smooth_surface(v,f,0.),v)


def test_open_and_invalid_inputs_are_rejected():
    v,f = sphere(80)
    for invalid in [f[1:],f.astype(float),np.vstack([f,[0,0,1]])]:
        with pytest.raises(ValueError):
            smooth_surface(v,invalid)
    with pytest.raises(ValueError):
        smooth_surface(v,f,-1.)


def test_face_ownership_and_unknown_area_are_conserved_separately():
    v,f = sphere(100)
    idx = np.arange(len(f))%4-1
    areas,unknown = patch_areas(v,f,idx,5)
    assert areas.shape==(5,) and (areas[3:]==0).all() and unknown>0.
    full,unassigned = patch_areas(v,f,np.zeros(len(f),int),1)
    np.testing.assert_allclose(areas.sum()+unknown,full[0])
    assert unassigned==0
    bigger,missing = patch_areas(v*2.,f,idx,5)
    np.testing.assert_allclose(bigger,4*areas)
    np.testing.assert_allclose(missing,4*unknown)
    with pytest.raises(ValueError):
        patch_areas(v,f,idx,1)

