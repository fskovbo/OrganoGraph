"""Known synthetic membrane directions, interrupted walls and ownership invariants."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from organograph.segmentation import tissue_walls as walls, tissue_refinement as joint
from organograph.segmentation import reconstruction_validation as validation
from test_bcat_local_review import prepare


def phantom(kind):
    z,y,x = np.indices((31,31,31))
    depth = z-15.
    peak = x-15.-.13*depth if kind!='stack' else depth
    signal = np.exp(-.5*(peak/.42)**2)
    if kind=='interrupted':
        signal[z<11] = 0.
    vol = dict(image=500.+1800.*signal,origin_xyz=np.zeros(3),spacing_zyx=np.ones(3),
               labels=np.ones_like(z,dtype=np.uint8),label_id=1)
    field = np.zeros((3,33,33,33))
    field[2] = 1.
    def face(k):
        a,b = np.indices((31,31))
        points = np.column_stack((a.ravel(),b.ravel(),np.full(a.size,k)))
        seg = np.array([[[15+.13*(k-15),i,k],[15+.13*(k-15),i+1,k]] for i in range(30)])
        return dict(sample_xyz=points,segments=seg,segment_edge=np.zeros(30,int))
    rec = dict(basal=face(1),apical=face(29))
    axis = np.array([0,0,1.]) if kind=='stack' else np.array([1.,0,0])
    rec['apical']['nuclei_xyz'] = 15.+np.stack((-4.*axis,4.*axis))
    rec['basal']['nuclei'] = pd.DataFrame(dict(cell_id=['first','second']))
    cases = pd.DataFrame(dict(i=[0],j=[1],patch=[12]))
    h,paths = walls.trace(rec,vol,field,walls.lateral.Parameters(),cases)
    return h.iloc[0],paths


def test_trace_follows_tilt_and_finds_known_edges():
    r,paths = phantom('lateral')
    assert r.verdict=='Continuous lateral' and r.basal_status==r.apical_status=='Existing edge'
    assert r.basal_x<14.5 and r.apical_x>15.5
    assert paths['basal_path'].shape[-1]==3
    assert r.basal_coverage>.8 and r.apical_coverage>.8


def test_transverse_sheet_and_interrupted_ribbon_are_distinct():
    stack,_ = phantom('stack')
    gap,_ = phantom('interrupted')
    assert stack.verdict=='Transverse' and stack.stack_strength>stack.lateral_strength
    assert gap.verdict=='Uncertain' and gap.basal_status=='Weak or interrupted'
    assert gap.basal_gap_um>=3. and gap.apical_coverage>.8


def test_disjoint_matching_can_decline_a_greedy_maximum_and_abstain():
    p = pd.DataFrame(dict(outer=[0,0,1,4,6],inner=[1,2,3,5,7],score=[2.,1.5,1.5,.1,10.],
                          best=[True,False,False,False,False],likely=False,sheet=False,
                          candidate=True,reopened=[False]*4+[True]))
    evidence = pd.DataFrame(dict(i=p.outer,j=p.inner,verdict='Uncertain',
                                 stack_strength=0.,lateral_strength=0.))
    matched = walls.match(p,evidence)
    assert matched.best.tolist()==[False,True,True,False,False]
    assert p.best.tolist()==[True,False,False,False,False]
    assert not matched.likely.any()


def test_selection_stability_and_provisional_roles():
    trace = pd.DataFrame(dict(outer=1,inner=2,test=['reference','shift +','shift -','deeper','shallower'],
                              best=True,likely=[True,False,False,True,True],verdict='Transverse'))
    out = joint.pair_review(trace).iloc[0]
    assert out.best and not out.likely and out.likely_rate==.6 and out.selection_rate==1.


@pytest.mark.parametrize('args,expected',[
    ((True,1.,6,.9,.8,False,False,3.8),'Projected occupant, no owner'),
    ((False,1.,6,.9,.8,False,False,3.8),'Possible missing nucleus'),
    ((False,.38,4,.5,.1,True,True,4.),'Possible fragment'),
    ((False,.95,6,.5,.15,True,True,4.),'Check shared boundary'),
    ((False,1.,6,.4,.32,False,False,4.),'Ambiguous')])
def test_vacancy_diagnoses(args,expected):
    assert joint._label(*args)==expected


def test_exchange_preserves_rim_and_never_mutates_input(monkeypatch):
    q,_,i,j = prepare(monkeypatch)
    saved = q.net.cells.copy()
    counts = set()
    for trial,swaps in joint._exchanges(q.net,q.owner[i]):
        group,_ = joint.poly._affected(q.net,trial)
        assert joint._rim(q.net,group)==joint._rim(trial,group)
        counts.add(swaps)
    assert 2 in counts and q.net.cells==saved


def test_existing_boundary_blocks_a_divider(monkeypatch):
    q,e,i,j = prepare(monkeypatch)
    validation._remove(q,e,35,36,i,j)
    row = SimpleNamespace(verdict='Continuous lateral',basal_status='Existing edge')
    assert joint._options(q,35,[row],1.9)==(False,'Trace reaches existing edge')
    assert q.assigned[j]<0

