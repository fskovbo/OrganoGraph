"""Synthetic tests for the curvature study. No local TIFF or previous fits required."""
import numpy as np
import pandas as pd
import pytest

from organograph.projection import wall_tracking as track
from organograph.segmentation import (bcat, bcat_polygons as poly, curvature_fit as model,
    curvature_topology as topology, curvature_validation as val, membrane_alignment as align,
    tissue_walls, nucleus_assignment as na)
from test_bcat_polygons import plane, honeycomb


def test_principal_directions_have_outward_sign_and_do_not_depend_on_origin():
    mesh = plane(n=43)
    xyz = mesh.v - mesh.v.mean(0)
    curvatures = [-.046,.022]
    mesh.v[:,2] = -.5*np.sum(curvatures*xyz[:,:2]**2,axis=1)
    n = np.c_[xyz[:,:2]*curvatures,np.ones(len(xyz))]
    field = model.surface_frame(bcat.SurfaceGraph(mesh),n,1.25)
    k = len(n)//2
    np.testing.assert_allclose(field['k'][k],curvatures,atol=.002)
    assert abs(field['direction'][k,0])>.999
    mesh.v += [315.,.05,-101.]
    other = model.surface_frame(bcat.SurfaceGraph(mesh),n,1.25)
    np.testing.assert_allclose(field['k'],other['k'],atol=1.e-9)


def test_compression_cap_sign_and_leave_one_out():
    k = np.array([[-1.,1.],[-.04,.01],[.01,.05],[-1.,-.01],[0.,.04]])
    r = model.stretch(k,'product',10.)
    np.testing.assert_allclose(r,[3.,np.exp(.2),1.,1.,1.])
    t = pd.DataFrame(dict(organoid=list('abc'),scale=2.,patch=0,k1=-.04,k2=.01,
                  dx=1.,dy=0.,dz=0.,area=45.,sides=6,support=.9,K=-.0004,
                  width_ratio=[100,np.exp(.2),np.exp(.2)]))
    report = model.cross_validate(t)
    fold = report.query("organoid=='a' and model=='product'")
    np.testing.assert_allclose(fold.slope,10.,atol=1.e-5)


def test_directional_mesh_changes_distances_but_preserves_physical_coordinates():
    s = bcat.SurfaceGraph(plane(n=9))
    field = {'direction':np.tile([1.,0.,0.],(len(s.v),1))}
    mesh = model.metric_mesh(s,field,np.full(len(s.v),2.),model.Initialization(size=0.,spacing=1.))
    x,y,_ = np.abs(s.v[s.edges[:,0]]-s.v[s.edges[:,1]]).T
    np.testing.assert_allclose(mesh.length[y==0],np.sqrt(2)*s.length[y==0])
    np.testing.assert_allclose(mesh.length[x==0],s.length[x==0]/np.sqrt(2))
    np.testing.assert_array_equal(mesh.v,s.v)
    np.testing.assert_allclose(mesh.laplacian.sum(1),0.,atol=1.e-12)


def test_q_gradient_and_area_preserving_frame():
    xy = np.array([[0.,0.],[3.,0.],[4.,.8],[2.,2.],[-.1,1.]])
    q,g = align.shape_jacobian(xy)
    direction = np.random.default_rng(42).normal(size=xy.shape)
    actual = (align.shape_jacobian(xy+1.e-6*direction)[0]-q)/1.e-6
    np.testing.assert_allclose(actual,(g*direction).sum(),atol=1.e-5)
    np.testing.assert_allclose(g.sum(0),0.,atol=1.e-12)
    net = honeycomb()
    surface = net.geometry.surface
    sample = next(iter(net.cells))
    before = net.cell_shape(sample)
    count = len(surface.v)
    f = {'direction':np.tile([1.,0.,0.],(count,1))}
    net.shape_metric = model.ShapeMetric(surface,f,np.full(count,2.))
    transform,scale = net.shape_metric(net,sample)
    np.testing.assert_allclose(np.linalg.det(transform),1.)
    assert scale<1
    after = net.cell_shape(sample)
    for key in ('shape_index','area','min_turn_deg'):
        assert before[key]==after[key]


def test_dense_line_quadrature_is_length_weighted():
    run = np.array([[[0.,0.,0.],[3.,0.,0.]],[[3.,0.,0.],[3.3,0.,0.]]])
    x,w,i = val.dense(run)
    assert np.all(w<=.200001)
    np.testing.assert_allclose(np.bincount(i,weights=w),[3.,.3])
    np.testing.assert_allclose(np.average(x,weights=w,axis=0),[1.65,0.,0.])


def test_adaptive_profile_does_not_follow_peak_beyond_the_neighbor():
    t = np.arange(-16,17)*.2
    data = np.exp(-.5*((t-1.)/.28)**2)
    settings = align.Parameters(crest_only=True)
    shift,w,_ = align.peaks(np.tile(data,(2,1)),np.array([[5.,5.],[5.,.65]]),settings)
    assert abs(shift[0]-1.)<.01 and w[0]>.9
    assert w[1]<.05
    _,bad,_ = align.peaks(np.full((1,len(t)),np.nan),np.ones((1,2)),align.Parameters())
    assert bad[0]==0.


def test_controlled_split_and_attenuation_do_not_change_parent():
    net = honeycomb(outer_ring=True)
    net.set_area_targets()
    s = net.geometry.surface
    f = dict(k=np.zeros((len(s.v),2)),direction=np.tile([1.,0.,0.],(len(s.v),1)))
    net.shape_metric = model.ShapeMetric(s,f,np.ones(len(s.v)))
    e = next(e for e,cs in net.edges().items() if set(cs)=={35,36})
    y = np.tile(net.evidence[:,None],(1,4))
    reduced = topology.dimmed(net,e,y,0.)
    assert np.any(y>reduced)
    np.testing.assert_array_equal(y[:,0],net.evidence)
    merged,log = poly.merge_proposal(net,e)
    c = log['cell_a']
    bank,score = topology.dividers(merged,c,y)
    trial,child = topology.insert(merged,c,bank,score['regular'].argmax())
    exact = na._edge_sites(net,e,np.linspace(0,1,25))
    assert topology.validation._distance(trial,c,child,exact)<.7
    assert len(trial.cells)==len(net.cells) and len(merged.cells)==len(net.cells)-1
    assert set(net.edges()[e])=={35,36}


def test_motion_guard_rejects_an_edge_that_passed_over_an_occupant():
    net = honeycomb(outer_ring=True)
    edge = next(e for e,c in net.edges().items() if set(c)=={35,36})
    index = na.PatchIndex(net)
    midpoint = np.mean([net.xyz[k] for k in edge],0)
    point = .95*midpoint+.05*index.regions[35].center
    guard = align.PreserveOwners(net,point[None],np.array([35]))
    moved = net.clone()
    for k in edge:
        moved.xyz[k] = net.xyz[k]+.3*(index.regions[35].center-midpoint)
    assert set(edge)<=guard.failures(moved)
    with pytest.raises(ValueError):
        guard.validate(moved)
    guard.validate(net)


def test_projected_steps_do_not_collapse_short_sides():
    net = honeycomb()
    guard = align.PreserveOwners(net,np.empty((0,3)),np.empty(0,int),min_edge=4.,project=True)
    ids = np.array(net.used_corners())
    x = np.array([net.xyz[k] for k in ids])
    uv = np.stack([net.node_charts[k].basis for k in ids])
    step = -.03*np.einsum('nd,ndk->nk',x-x.mean(0),uv)
    corrected = guard.clip_steps(net,ids,step)
    assert np.isfinite(corrected).all()
    assert np.linalg.norm(step-corrected)>.1


def test_fixed_route_reproduces_earlier_recurrence():
    rng = np.random.default_rng(17)
    slab = rng.random((3,16,5,31))*1300.
    length = np.array([0,8,15])
    p = track.Tracking()
    response,_,_ = track.response(slab,p)
    expected,_ = tissue_walls._route(response[...,0],length)
    seen,turn,_ = track.follow(slab,length,p)
    np.testing.assert_allclose(seen,expected)
    assert not turn.any()


@pytest.mark.parametrize('method',[track.posterior,track.follow])
def test_held_out_planes_cannot_affect_predicted_offsets(method):
    data = np.full((2,18,5,31),500.)
    for k in range(18):
        data[:,k,:,15+min(4,k//2)] = 1600.
    length = np.array([17,11])
    p = track.Tracking(window=8,spring=.002,turn=.095,gain=.2)
    def predict(x):
        result = method(x,length,p,omit=True)
        return result[0][0] if method is track.posterior else result[0]
    a = predict(data)
    data[:,2::3] = 900.
    data[:,2::3,:,9] = 10000.
    np.testing.assert_allclose(predict(data),a)
    np.testing.assert_allclose(a[:,0],0.)
    np.testing.assert_allclose(a[:,9],1.6,atol=.2)
    np.testing.assert_allclose(a[1,11:],a[1,11])


def test_excluded_depth_and_end_trim_are_respected():
    rng = np.random.default_rng(1)
    data = rng.random((2,14,5,31))*5000
    excluded = np.zeros((2,14),bool)
    excluded[:,6:9] = True
    args = (np.array([13,13]),track.Tracking(turn=.1))
    first,spread = track.posterior(data,*args,excluded=excluded,trim=2)
    data[excluded] = 0.
    data[:,12:] = 0.
    second,other = track.posterior(data,*args,excluded=excluded,trim=2)
    np.testing.assert_allclose(first[:2],second[:2])
    np.testing.assert_allclose(spread,other)
    assert np.isfinite(spread).all()
    with pytest.raises(ValueError):
        track.posterior(data,*args,temperature=0.)


def test_recycled_trial_corner_ids_get_a_new_local_frame():
    net = honeycomb()
    surface = net.geometry.surface
    field = {'direction':np.tile([1.,0.,0.],(len(surface.v),1))}
    ratio = np.ones(len(surface.v))
    ratio[-1] = 2.
    prior = model.ShapeMetric(surface,field,ratio)
    c = next(iter(net.cells))
    assert prior(net,c)[0] is None
    other = net.clone()
    other.cells[c] = tuple(list(net.cells[c]))
    for k in other.cells[c]:
        other.anchors[k] = surface.v[-1]
    assert prior(other,c)[0] is not None
    assert prior(net,c)[0] is None

