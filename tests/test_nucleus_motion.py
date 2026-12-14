"""Transverse flow, geometry and safeguards for Bcat notebook 12."""
from types import SimpleNamespace

import numpy as np
import pytest

from organograph.projection.nucleus_motion import MotionParameters, SurfaceMotion, fit_motion
from organograph.segmentation.bcat import SurfaceGraph


def test_affine_separates_asymmetric_expansion_and_handles_axis_sign():
    rng = np.random.default_rng(42)
    angle = rng.uniform(-np.pi,np.pi,(1,300))
    axis = np.stack((np.cos(angle),np.sin(angle)),axis=2)
    offset = rng.uniform(-4,4,axis.shape)+[2.,0.]
    v = [.15,-.2]+offset @ np.array([[.12,.04],[.03,.15]])
    speed = (axis*v).sum(axis=2)
    p = MotionParameters(translation_penalty=.0001,deformation_penalty=.0003)
    weights = np.ones_like(speed)
    plain = fit_motion(axis,speed,offset,weights,False,p)[0]
    affine = fit_motion(axis,speed,offset,weights,True,p)[0]
    assert plain[0,0]>.3
    np.testing.assert_allclose(affine,[[.15,-.2]],atol=.006)
    np.testing.assert_allclose(fit_motion(-axis,-speed,offset,weights,True,p)[0],affine)
    speed[:,::20] += 5.
    robust = fit_motion(axis,speed,offset,weights,True,p)[0]
    np.testing.assert_allclose(robust,affine,atol=.04)


def plane_motion(velocity=.4):
    n = 25
    y,x = np.indices((n,n))
    v = np.c_[x.ravel()-12.,y.ravel()-12.,np.zeros(x.size)]
    i = np.arange(x.size).reshape(n,n)[:-1,:-1].ravel()
    f = np.r_[np.c_[i,i+1,i+n],np.c_[i+1,i+n+1,i+n]]
    s = SurfaceGraph(SimpleNamespace(v=v,f=f))
    obs = np.zeros((18,len(v),5))
    obs[:,::2,0] = 1.
    obs[:,1::2,1] = 1.
    obs[:,::2,3] = velocity
    obs[:,:,4] = 1.
    return SurfaceMotion(s,np.tile([0.,0.,1.],(len(v),1)),obs,np.arange(1.25,9.5,.5))


@pytest.mark.parametrize('layered',[True,False])
@pytest.mark.parametrize('affine',[True,False])
def test_projection_reverses_inward_tilt_and_keeps_subvertex_steps(layered,affine):
    field = plane_motion()
    x = np.zeros((4,3))
    x[-1] = np.nan
    d = np.array([6.5,1.5,3.25,np.nan])
    z = np.full(len(x),3.25)
    result = field.project(x,d,z,np.zeros(len(d)),affine=affine,layered=layered)
    np.testing.assert_allclose(result['xyz'][:3,0],[-1.3,.7,0.],atol=.04)
    np.testing.assert_allclose(result['xyz'][:3,1:],0.,atol=.01)
    assert np.isnan(result['xyz'][-1]).all()
    assert result['reason'].tolist()==['accepted','accepted','near target','no projection']
    assert np.all(result['return_um'][:2]<.01)


def test_change_of_direction_and_depth_clipping():
    field = plane_motion()
    field.obs[9:,::2,3] = -.4
    x = np.zeros((2,3))
    r = field.project(x,np.array([9.25,12.]),np.full(2,1.25),np.zeros(2),affine=False,layered=True)
    np.testing.assert_allclose(r['initial_um'],[9.25,9.75])
    np.testing.assert_allclose(r['xyz'],0.,atol=.01)
    assert all(r['reason']=='negligible shift')


@pytest.mark.parametrize('missing',[False,True])
def test_parallel_walls_or_absent_evidence_cannot_drive_a_shift(missing):
    field = plane_motion()
    field.obs[:,1::2,4] = 0.
    if missing:
        field.obs[:,:,:] = 0.
    x = np.zeros((1,3))
    r = field.project(x,np.array([6.]),np.array([2.]),np.zeros(1),affine=True,layered=True)
    assert r['reason'][0]=='weak evidence'
    np.testing.assert_array_equal(r['xyz'],x)
    assert r['confidence'][0]==0.


def test_oversized_shift_and_unreliable_normal_are_rejected():
    field = plane_motion()
    field.p = MotionParameters(max_shift_um=1.)
    r = field.project(np.zeros((2,3)),np.full(2,8.),np.full(2,2.),np.array([0.,6.]),affine=False,layered=False)
    assert r['reason'].tolist()==['shift limit','uncertain normal']
    np.testing.assert_array_equal(r['xyz'],np.zeros((2,3)))
    with pytest.raises(ValueError):
        MotionParameters(radius_um=3.)
