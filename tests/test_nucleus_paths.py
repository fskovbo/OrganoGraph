"""Known membrane geometry and missing-signal controls for notebook 13."""
from types import SimpleNamespace

import numpy as np
import pytest

from organograph.projection import nucleus_paths as paths
from organograph.projection.layer_flow import pair_flow


P = paths.PathParameters(pixel_um=.25)
Y,X = np.mgrid[-10.:10.01:.25,-10.:10.01:.25]
T = np.linspace(0,1,11)[:,None,None]


def ridge(d):
    return np.exp(-.5*(d/.4)**2)


def grid(n):
    y,x = np.indices((n,n))
    v = np.c_[x.ravel(),y.ravel(),np.zeros(n*n)]
    i = np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
    f = np.r_[np.c_[i,i+1,i+n],np.c_[i+1,i+n+1,i+n]]
    return SimpleNamespace(v=v, f=f)


def test_deeper_motion_continues_at_shared_slab_with_known_sign():
    mesh = grid(5)
    mesh.v[:,:2] += 4.
    normals = np.tile([0.,0.,-1.],(len(mesh.v),1))
    z,y,x = np.indices((62,65,65))
    depths = np.arange(0.,15.25,.25)
    def line(x,z):
        return 200.+1300.*ridge(x-6.-.3*(z-10.))
    image = line(.2*x,.25*z)
    data = dict(mesh=mesh, image=image, labels=np.ones_like(image), label_id=1, normals=normals,
                profiles=line(mesh.v[:,0,None],depths), offsets=depths,
                origin_xyz=[0.,0.,0.],spacing_zyx=[.25,.2,.2])
    flow = pair_flow(**data,depth_range_um=(9.5,15.),patch_um=4.8)
    np.testing.assert_array_equal(flow['centers'],np.arange(9.75,14.75,.5))
    np.testing.assert_allclose(flow['velocity'][:4,12,0],.3,atol=.06)
    with pytest.raises(ValueError):
        pair_flow(**data,depth_range_um=(9.5,16.))


def test_radial_tracking_of_tilted_cell_with_changing_width():
    field = ridge(np.hypot(X-1.5*T,Y+.8*T)-(3.1+.55*T))
    uv,q,r = paths.interior_track(field,np.zeros((11,2)),P)
    np.testing.assert_array_equal(uv[0],0.)
    np.testing.assert_allclose(uv[-1],[1.5,-.8],atol=.25)
    assert q.mean()>.7
    assert np.nanmean(r[-1])>np.nanmean(r[0])


@pytest.mark.parametrize('sign',[-1.,1.])
def test_wall_side_at_the_nucleus_resolves_ambiguous_endpoint(sign):
    field = ridge(X-sign*(1.-T)*1.5)
    zero = np.zeros((11,2))
    axis,pos,quality = paths.trace_wall(field,zero,P)
    assert axis[0]*sign<-.9 and pos[0]<-1. and abs(pos[-1])<.3 and quality>.95
    out = project(field)
    assert out['notes']['sided']=='nuclear side'
    assert out['xyz']['sided'][0]*sign<-.7
    assert out['xyz']['polish'][0]*sign<-.4
    field[3:7] = 0.
    assert paths.trace_wall(field,zero,P) is None


def project(field):
    mesh = grid(23)
    mesh.v[:,:2] -= 11.
    n = np.tile([0.,0.,1.],(len(mesh.v),1))
    x = mesh.v[:,0]
    surface = paths.Surface(mesh,n,ridge(x),abs(x))
    return paths.refine(field,{key:np.zeros(3) for key in paths.STAGES[:3]},
                        np.array([0.,0.,-8.]),np.eye(3),8.,3.,surface,P)


def test_path_cost_penalizes_crossing_and_does_not_reward_missing_signal():
    field = ridge(X-.9)+np.zeros_like(T)
    curves = np.zeros((3,11,2))
    curves[1,:,0] = 2*T.ravel()
    curves[2,:,0] = 20*T.ravel()
    cost,crossing,_ = paths.path_costs(field,curves,curves[0],P.pixel_um)
    assert cost[1]>cost[0] and crossing[1]>.6 and crossing[0]==0.
    assert not np.isfinite(cost[2])


def test_curved_alternative_avoids_a_membrane_with_fixed_endpoints():
    field = ridge(X)*np.exp(-.5*((T-.5)/.14)**2)
    result = project(field)
    i = paths.STAGES.index('paths')
    assert result['costs'][i]<result['costs'][i-1]
    assert result['crossings'][i]<result['crossings'][i-1]
    np.testing.assert_allclose(result['xyz']['paths'],np.zeros(3),atol=1.e-6)
    assert np.linalg.norm(result['tracks']['paths'][5])>.4


def test_endpoint_preference_needs_local_evidence_and_respects_center():
    dark = project(np.zeros((11,*X.shape)))
    for point in dark['xyz'].values():
        np.testing.assert_array_equal(point,0.)
    centered = project(ridge(np.hypot(X,Y)-3.)+np.zeros_like(T))
    np.testing.assert_array_equal(centered['xyz']['polish'],0.)


def test_endpoint_preference_is_bounded_and_moves_toward_offset_interior():
    out = project(ridge(np.hypot(X-1.5,Y)-3.)+np.zeros_like(T))
    step = np.linalg.norm(out['xyz']['polish']-out['xyz']['paths'])
    assert .1<step<=P.max_polish_um+1.e-6
    assert out['xyz']['paths'][0]<out['xyz']['polish'][0]<1.5
    assert out['notes']['polish']=='interior preference'


def test_nucleus_section_starts_at_measured_xyz_and_excludes_other_labels():
    z,y,x = np.indices((25,100,100))
    volume = dict(image=100.+5000.*ridge(x*.25-12.),labels=np.ones_like(x),label_id=1,
                  origin_xyz=[0.,0.,0.],spacing_zyx=[.5,.25,.25])
    origin = np.array([12.,12.,3.])
    field,d = paths.sections(volume,origin,np.eye(3),8.,3.,P)
    np.testing.assert_allclose(d[[0,-1]],[8.,3.])
    assert field[0,len(field[0])//2,len(field[0])//2]>1.
    volume['labels'][6] = 2
    assert paths.sections(volume,origin,np.eye(3),8.,3.,P) is None
