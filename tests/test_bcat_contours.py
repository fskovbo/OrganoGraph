"""Synthetic basal membrane traces, with no nuclei or TIFF files."""
from types import SimpleNamespace
import numpy as np
import pytest

from organograph.segmentation import basal_contours as model, bcat
from test_bcat_polygons import plane, honeycomb


def test_dim_gain_requires_repeated_depth_structure():
    s = bcat.SurfaceGraph(plane(22))
    a = .16+.15*np.sin(s.v[:,0]*1.8)
    quality = np.zeros(len(a))
    for b in [.32-a, np.full_like(a,.16),np.full_like(a,np.nan)]:
        result = model.weak_signal(s,np.c_[a,b],quality)
        np.testing.assert_array_equal(result['gain'],1.)
        np.testing.assert_array_equal(result['seed_quality'],0.)
    result = model.weak_signal(s,np.c_[a,a],quality)
    assert 1.8<result['gain'].min()<=result['gain'].max()<=2.5
    assert (result['seed_quality']>.15).all()
    np.testing.assert_array_equal(quality,0.)


def strip(response):
    p = model.Search()
    t = np.linspace(.08,.92,p.samples)
    d = p.step*np.arange(-19,20)
    score = response(t[:,None],d[None,:])
    return dict(edges=np.array([[0,1]]),t=t,length=np.array([8.]),d=d,score=score[None])


def test_shifted_parallel_line_wins_over_one_crossing():
    data = strip(lambda t,d: np.maximum(np.exp(-((d-1.2)/.4)**2), (abs(t-.5)<.055)*1.1))
    result = model.coherent_targets(data,model.Search())
    np.testing.assert_allclose(result['pos'],1.2,atol=.125)
    assert result['weight'].mean()>.8


def test_cubic_requires_sustained_improvement_and_bounded_slope():
    p = model.Search(peak_weight=.35)
    flat = strip(lambda t,d: 0*t+0*d+.53)
    assert not list(model.choose_arcs(flat,p))
    data = strip(lambda t,d: np.exp(-((d-4*t*(1-t)*(.60+.48*(2*t-1)))/.32)**2))
    (i,mid,skew,gain), = model.choose_arcs(data,p)
    assert i==0 and gain>p.min_gain
    np.testing.assert_allclose((mid,skew),(.60,.48),atol=.13)
    assert 4*(abs(mid)+abs(skew))/data['length'][0]<=p.slope


def test_shared_arc_stays_on_surface_and_preserves_endpoints():
    net = honeycomb()
    key = next(e for e,pair in net.edges().items() if len(pair)==2)
    segments, faces = model.arc(net,key,.37,.11)
    assert len(segments)==len(faces)>1
    np.testing.assert_allclose(segments[:-1,1],segments[1:,0],atol=1.e-7)
    np.testing.assert_allclose(segments[[0,-1],[0,1]],[net.xyz[j] for j in key],atol=1.e-7)
    np.testing.assert_allclose(segments[:,:,2],0.)
    assert key not in net.saved_curves


def test_opening_acute_angles_is_local_and_bounded():
    frame = SimpleNamespace(basis=np.eye(3)[:,:2])
    net = SimpleNamespace(cells={0:(0,1,2)},xyz={0:[0,0,0],1:[2,0,0],2:[1,.19,0]},
                          node_charts={k:frame for k in range(3)})
    delta = model.open_angles(net,np.arange(3),np.zeros((3,2)),50.)
    assert np.max(np.linalg.norm(delta,axis=1))<=.72001
    assert delta[2,1]>.19
    np.testing.assert_allclose(delta.sum(0),0.,atol=.01)


def test_two_sided_basin_loses_weakest_interface():
    s = SimpleNamespace(edges=np.array([[0,1],[0,2],[1,2]]), dual_length=np.ones(3))
    labels = np.array([4,3,7])
    after = model.collapse_degenerate(s,labels,np.array([.6,.03,.95]),[{'cell':4}])
    np.testing.assert_array_equal(after,[3,3,7])
    np.testing.assert_array_equal(labels,[4,3,7])


@pytest.mark.parametrize('bad',[dict(radius=0),dict(step=-1),dict(samples=3),dict(bend=3.)])
def test_bad_search_parameters(bad):
    with pytest.raises(ValueError):
        model.Search(**bad)


def test_recover_hexagon_junctions_after_a_missed_wall():
    net = honeycomb()
    def distance(edge):
        return np.linalg.norm(np.mean([net.xyz[j] for j in edge],axis=0)[:2]-16)
    edge = min((key for key,pair in net.edges().items() if len(pair)==2),key=distance)
    merged,change = model.poly.merge_proposal(net,edge)
    candidate,cut = next(model._dividers(merged,change['cell_a'],net.evidence,True))
    trial = model.refit_ends(candidate,cut['new_edge'])
    expected = np.array([net.xyz[k] for k in edge])
    actual = np.array([trial.xyz[k] for k in cut['new_edge']])
    distances = np.linalg.norm(actual[:,None]-expected,axis=2)
    assert np.max(distances.min(0))<.1
    assert len(trial.edges()[cut['new_edge']])==2
    assert all(len(trial.cells[c])==6 for c in trial.edges()[cut['new_edge']])
    for k in candidate.used_corners():
        if k not in cut['new_edge']:
            np.testing.assert_array_equal(candidate.xyz[k],trial.xyz[k])

