"""Synthetic tests for the directional basal review, without sample data."""
import numpy as np
import pandas as pd
import pytest

from organograph.segmentation import saddle_refinement as saddle
from organograph.segmentation import reconstruction_validation as validation
from test_bcat_local_review import prepare


def test_principal_sign_and_area_preservation():
    u,v = np.mgrid[-4:5,-4:5].reshape(2,-1)
    normal = np.array([0.,0.,1.])
    xyz = np.column_stack((u,v,.05*u**2-.02*v**2))
    k,axes = saddle.principal(xyz+[12.,55.,1.],normal)
    np.testing.assert_allclose(k,[-.10,.04],atol=1.e-10)
    np.testing.assert_allclose(abs(axes[:,0]),[1,0,0],atol=1.e-10)
    transform = saddle.metric(axes[:,0],normal,2.)
    np.testing.assert_allclose(np.cross(*transform.T),normal)
    np.testing.assert_allclose(transform,-saddle.metric(-axes[:,0],normal,2.))
    # A rectangle compressed along x is closer to square after the correction.
    cell = np.array([[[0.,0.,0.],[2.,0.,0.],[2.,4.,0.],[0.,4.,0.]]])
    area,loss = saddle._cost(cell@transform)
    assert area[0]==pytest.approx(8.) and loss<saddle._cost(cell[:,:,:2])[1]
    assert saddle._cost(cell[:,:,[1,0,2]][:,::-1]@transform)[1]>loss
    with pytest.raises(ValueError):
        saddle.principal(xyz[:6],normal)


def test_tracking_follows_a_translating_membrane(monkeypatch):
    q,_,_,_ = prepare(monkeypatch)
    chart = q.net.geometry.chart(np.array([18.,18.,0.]),7.)
    y = (q.net.geometry.surface.v-chart.origin)@chart.basis[:,1]
    values = np.exp(-.5*((y[:,None]-np.array([0.,0.,.5,1.,1.]))/.33)**2)
    uv = np.array([[[-3.,0.],[3.,0.]]])
    _,coverage,shifts = saddle._follow(dict(chart=chart,uv=uv,field=values),[0])
    assert coverage.min()>.9 and shifts[0,-1]>.5
    assert np.abs(np.diff(shifts)).max()<=.5
    _,absent,_ = saddle.contrast(chart,uv,np.full_like(values,np.nan))
    assert not absent.any()


def hidden(monkeypatch):
    q,e,i,j = prepare(monkeypatch)
    validation._remove(q,e,35,36,i,j)
    geom = pd.DataFrame([dict(dx=1.,dy=0.,dz=0.,stretch=1.,target=31.)],index=[35])
    field = np.tile(q.net.evidence[:,None],(1,5))
    proposal = saddle.scan(q,[35],geom,field,{}).iloc[0]
    assert proposal.separated and proposal.supported_bands==4
    assert proposal.loss==pytest.approx(proposal.plain)
    return q,proposal,i,j


def test_split_retains_established_assignments(monkeypatch):
    q,p,i,j = hidden(monkeypatch)
    previous = q.xyz.copy()
    child,extra,_ = saddle._split(q,35,p,claim=True)
    assert extra==j and q.assigned[j]==child and q.assigned[i]==35
    np.testing.assert_array_equal(q.xyz,previous)
    actual,hits = saddle.na.PatchIndex(q.net).locate(q.xyz)
    np.testing.assert_array_equal(actual,q.assigned)
    assert (hits==1).all() and not saddle.poly.crossing_edges(q.net)
    assert saddle._sensitivity(q,child,extra)[1]==6
    assert saddle._match_lines(p,p)==0


@pytest.mark.parametrize('flag',['paired','protected','deferred','stack'])
def test_sensitive_owners_allow_preview_only(monkeypatch,flag):
    q,p,i,j = hidden(monkeypatch)
    if flag=='paired':
        q.partners = {i:j,j:i}
    elif flag=='stack':
        q.t.loc[j,'volume_flag'] = flag
    else:
        getattr(q,flag)[j] = True
    assignment = q.assigned.copy()
    old = q.net
    with pytest.raises(ValueError,match='layer review'):
        saddle._split(q,35,p,claim=True)
    assert q.net is old and q.owner[j]==35
    child,extra,_ = saddle._split(q,35,p,claim=False)
    assert extra==-1 and q.owner[j]==child
    np.testing.assert_array_equal(q.assigned,assignment)
