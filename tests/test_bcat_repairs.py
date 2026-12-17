"""Shared membrane geometry, evidence gates and spline derivatives."""
import numpy as np
import pytest
from organograph.segmentation import membrane_repair as mr, membrane_splines as ms
from test_bcat_polygons import honeycomb


def center_edge(net):
    return min((e for e,v in net.edges().items() if len(v)==2),
               key=lambda e:np.linalg.norm(np.mean([net.xyz[k] for k in e],axis=0)[:2]-16.))


def test_division_recovers_deleted_honeycomb_wall_without_changing_perimeter():
    net = honeycomb()
    e = center_edge(net)
    truth = np.stack([net.xyz[k] for k in e])
    union,c = mr.join(net,e)
    proposals = mr.Cuts(union,c,net.evidence,31.,np.empty((0,4)),mr.Policy())
    assert proposals.rows and proposals.rows[0]['strength']>.55
    trial,change = proposals.apply(union,proposals.rows[0])
    wall = change['new_edge']
    actual = np.stack([trial.xyz[k] for k in wall])
    assert np.linalg.norm(actual[:,None]-truth,axis=2).min(1).max()<.4
    def length(graph,skip):
        return sum(np.linalg.norm(line[:,1]-line[:,0],axis=1).sum()
                   for e in graph.edges() if e!=skip for line,_ in [graph.edge_line(e)])
    np.testing.assert_allclose(length(union,None),length(trial,wall),atol=1.e-7)
    assert not mr.poly.crossing_edges(trial)
    assert len(trial.edges()[wall])==2


def test_two_votes_do_not_draw_a_wall_in_blank_or_unobserved_image():
    net = honeycomb()
    e = center_edge(net)
    points = np.array([np.r_[np.mean([net.xyz[k] for k in net.cells[c]],0),1.] for c in net.edges()[e]])
    union,c = mr.join(net,e)
    for z in [0.,.6,np.nan]:
        field = np.full_like(net.evidence,z)
        opts = mr.Cuts(union,c,field,31.,points,mr.Policy(expanded=True,guarded=True))
        assert not opts.rows


def test_triangle_permission_is_opt_in():
    net = honeycomb()
    c = net.edges()[center_edge(net)][0]
    with pytest.raises(ValueError):
        mr.poly.split_proposal(net,c,1,2)
    tri,info = mr.poly.split_proposal(net,c,1,2,allow_triangle=True)
    assert min(len(tri.cells[k]) for k in tri.edges()[info['new_edge']])==3


def test_spline_derivatives_include_orientation_and_shared_junctions():
    net = honeycomb()
    model = ms.Splines(net,net.evidence)
    rng = np.random.default_rng(42)
    x = rng.normal(0,.12,size=model.xyz.size//3*2)
    move = rng.normal(0,.5,size=x.shape)
    _,g = model.objective(x)
    eps = 2.e-7
    numerical = (model.objective(x+eps*move)[0]-model.objective(x-eps*move)[0])/(2*eps)
    np.testing.assert_allclose(move@g,numerical,atol=1.e-5)
    assert model.objective(model.solve(steps=5).x)[0] < model.objective(np.zeros_like(x))[0]


@pytest.mark.parametrize('param',[dict(grid=0.),dict(merge=.9),dict(gain=-.1),dict(prior=1.1)])
def test_bad_policy(param):
    with pytest.raises(ValueError):
        mr.Policy(**param)
