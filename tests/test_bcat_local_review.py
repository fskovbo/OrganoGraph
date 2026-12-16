"""No experimental files. Translation controls and one-ring geometry invariants."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter

from organograph.projection import nucleus_calibration as calibration
from organograph.segmentation import local_reconstruction as local
from organograph.segmentation import reconstruction_validation as validation
from test_bcat_polygons import honeycomb


def test_registration_modes_are_explicit():
    assert not calibration.calibrate().registration.enabled
    assert calibration.calibrate('manual',offset_xyz_um=[1,2,3]).registration.offset_xyz_um==(1,2,3)
    with pytest.raises(ValueError):
        calibration.calibrate('manual')
    with pytest.raises(ValueError):
        calibration.calibrate('auto',offset_xyz_um=[1,2,3])
    with pytest.raises(ValueError):
        calibration.calibrate('off',offset_xyz_um=[1,2,3])


@pytest.mark.parametrize('delta', [(-1.2,.8,0.), (.8,-.4,.6)])
def test_calibrate_independent_images(delta):
    spacing = np.array([.6,.4,.4])
    origin = np.array([3.,1.,-2.])
    xyz = np.indices((6,6,6)).reshape(3,-1).T*7.2+7.2
    field = np.zeros((86,128,128))
    field[tuple(np.rint((xyz+delta)[:,::-1]/spacing).astype(int).T)] = 1.
    field = 1.-50.*gaussian_filter(field,.75/spacing)
    result = calibration.calibrate('auto',bcat=field,measured_xyz=xyz+origin,
                                   spacing_zyx=spacing,origin_xyz=origin)
    np.testing.assert_allclose(result.registration.offset_xyz_um,delta)
    assert len(result.folds)==8 and all(f['gain']>0 for f in result.folds)


def test_failed_checks_abstain_and_warn():
    options = dict(bcat=np.ones((35,35,35)),spacing_zyx=np.ones(3),origin_xyz=np.zeros(3))
    for xyz in (np.zeros((2,3)),np.repeat([[15.,15.,15.]],80,axis=0)):
        with pytest.warns(UserWarning,match='OFF'):
            assert not calibration.calibrate('auto',measured_xyz=xyz,**options).registration.enabled
    grid = np.array([[0,0,0],[1,1,1],[-1,-1,-1],[2,2,2]])
    blocks = np.repeat(np.arange(8),12)
    scores = np.stack([np.zeros(len(blocks)),(blocks<6)*.5,(blocks>=6)*.5,np.zeros(len(blocks))])
    scores[1,blocks>=6] = -.1
    decision = calibration._translation(grid,scores,blocks)
    assert not decision.registration.enabled
    assert 'Inconsistent' in decision.reason


def prepare(monkeypatch):
    net = honeycomb(outer_ring=True)
    net.set_area_targets()
    index = local.na.PatchIndex(net)
    ids = list(net.cells)
    xyz = np.array([index.regions[c].center for c in ids])
    t = pd.DataFrame(xyz,columns=list('xyz')).assign(cell_id=ids,containing_patch=ids,assigned_patch=ids,
             projection_um=4.,second_layer_flag=False,deferred=False,protected=False,
             moved_um=0.,surface_move_um=0.,apical_patch=ids,apical_before=ids,apical_count=1,
             valid=True,method='unchanged',recovered=False,volume_flag='')
    apical = dict(nuclei=t.assign(reason='hit',margin_um=2.),nuclei_xyz=xyz,edges=pd.DataFrame(),
                  pairs=pd.DataFrame(dict(best=np.zeros(0,dtype=bool))),
                  patches=pd.DataFrame(dict(patch_id=ids,boundary_support=1.)))
    base = dict(nuclei=t,sheets=pd.DataFrame())
    monkeypatch.setattr(local,'restore',lambda rec:net)
    review = local.Review(dict(basal=base,basal_before=base,apical=apical))
    edge = next(e for e,cs in net.edges().items() if set(cs)=={35,36})
    return review,edge,ids.index(35),ids.index(36)


def test_refit_keeps_owner_and_outer_perimeter(monkeypatch):
    base,e,i,j = prepare(monkeypatch)
    q = validation._copy(base)
    validation._remove(q,e,35,36,i,j)
    cells = local.ring(q.net,35)
    moving = local._interior(q.net,cells)
    fixed = {k:q.net.xyz[k].copy() for k in q.net.used_corners() if k not in moving}
    outcome = q.split(35)
    assert outcome['accepted'] and q.assigned[i]==35 and q.assigned[j]==outcome['child']
    np.testing.assert_array_equal(q.xyz,base.xyz)
    assert 36 in base.net.cells and 36 not in q.net.cells
    for k,point in fixed.items():
        np.testing.assert_array_equal(q.net.xyz[k],point)
    assert not local.poly.crossing_edges(q.net)
    actual,hits = local.na.PatchIndex(q.net).locate(q.xyz)
    np.testing.assert_array_equal(actual,q.assigned)
    assert (hits==1).all()


def test_pair_veto_and_protected_cell(monkeypatch):
    q,e,i,j = prepare(monkeypatch)
    validation._remove(q,e,35,36,i,j)
    q.partners = {i:j,j:i}
    key = tuple(sorted((i,j)))
    assert q._evidence(key)[key]<0
    q.sheets[key] = SimpleNamespace(sheet='lateral',lateral_score=.8)
    assert q._evidence(key)[key]>0
    q.visible[j] = False
    assert q._evidence(key)[key]<0
    q.protected[i] = True
    assert not q.split(35)['accepted']


def test_hidden_center_and_false_boundary(monkeypatch):
    base,e,i,j = prepare(monkeypatch)
    q = validation._copy(base)
    q.xyz[i] = np.nan
    q.owner[i] = q.assigned[i] = -1
    assert q.vacancy(35)['method']=='Preserve outline'
    assert np.isfinite(base.xyz[i]).all() and base.assigned[i]==35
    q = validation._copy(base)
    # A diameter of a regular hexagon passes exactly through a centered nucleus.
    q.xyz[i] += [1.1,.8,0.]
    child = validation._false_divider(q,35,i)
    assert child is not None
    outcome = q.vacancy(child)
    assert outcome['accepted'] and outcome['neighbor']==35
    assert child not in q.net.cells
    np.testing.assert_array_equal(base.assigned,q.assigned)


def test_round_clear_interior_vetoes_apical_and_volume_split(monkeypatch):
    q,_,i,j = prepare(monkeypatch)
    c = q.owner[i]
    q.targets[c] = q.net.cell_shape(c)['area']/1.5
    q.xyz[[i,j]] = q.xyz[i]+np.array([[-1.,0.,0.],[1.,0.,0.]])
    q.owner[j],q.assigned[j] = c,-1
    q.sheets[tuple(sorted((i,j)))] = SimpleNamespace(sheet='lateral',lateral_score=.95)
    assert q._separate(i,j)
    old = q.net.cells.copy()
    row = q.split(c)
    assert not row['accepted'] and 'Intact outline' in row['reason']
    assert q.net.cells==old and q.assigned[j]==-1


def test_ridge_search_distinguishes_sustained_signal_from_crossing(monkeypatch):
    q,_,i,j = prepare(monkeypatch)
    net,c = q.net,q.owner[i]
    region = local.na.PatchRegion(net,c)
    center = region.center
    # A thin horizontal wall. A perpendicular chord is bright only at one point.
    net.basal_excess = .45*np.exp(-((net.geometry.surface.v[:,1]-center[1])/.38)**2)
    xyz = center+np.array([[-.95,-.75,0.],[.95,.75,0.]])
    cut,peak,coverage = local._ridge_cut(net,c,xyz,region,.4)
    assert peak>.1 and coverage>.75
    a,b = cut[2]
    assert abs(b[1]-a[1])<.15*abs(b[0]-a[0])
    cross = center+np.array([[0.,-2.,0.],[0.,2.,0.]])
    chart = region.chart
    ends = (cross-chart.origin)@chart.basis
    _,wrong = local._ridge_profile(chart,net.basal_excess,ends[None])
    assert wrong[0]<.2

