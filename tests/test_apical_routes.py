"""Synthetic tests for competitive apical nucleus tracking."""
import sys
from pathlib import Path

import numpy as np
import pytest

from organograph.projection import apical_routes as ar, lateral


@pytest.fixture(scope='module')
def controls():
    scripts = str(Path(__file__).resolve().parents[1]/'scripts')
    sys.path.insert(0,scripts)
    try:
        import check_bcat_apical_routes as examples
        return examples
    finally:
        sys.path.remove(scripts)


def test_tilt_bend_and_hidden_signal(controls):
    results = controls.benchmark().set_index(['case','method'])
    assert results.loc[('control','guarded'),'moved'] == 0
    for case in ('tilt','bend','dim interval'):
        before = results.loc[(case,'previous')]
        after = results.loc[(case,'guarded')]
        assert before.correct == 6 and after.correct == 9
        assert after.moved == 3 and after.max_um < .4


def test_chain_replaces_the_middle_occupant_and_respects_cost():
    # Two nuclei at A and one at B. Only the B occupant can reach C.
    owner = np.array([0,0,1])
    confidence = np.ones(3)
    i,j = np.array([0,1,2]),np.array([1,1,2])
    cost = np.array([.04,.02,.03])
    choose = ar.allocate(owner,confidence,i,j,cost,.13)
    np.testing.assert_array_equal(choose,[-1,1,2])
    assert np.all(ar.allocate(owner,confidence,i,j,cost,.04) == -1)
    # A missing detection is preferable to a vacancy transferred from B.
    assert np.all(ar.allocate(np.array([0,1]),confidence,np.array([1]),
                              np.array([2]),np.array([.001]),.13) == -1)


def test_chain_row_order_and_blocked_routes():
    owner = np.array([0,0,1])
    i,j = np.array([0,1,2]),np.array([1,1,2])
    cost = np.array([.04,.02,.03])
    perm = np.array([2,0,1])
    chosen = ar.allocate(owner[perm],np.ones(3),np.argsort(perm)[i],j,cost,.13)
    np.testing.assert_array_equal(chosen[np.argsort(perm)], [-1,1,2])
    cost[2] = np.inf
    assert np.all(ar.allocate(owner,np.ones(3),i,j,cost,.13) == -1)
    with pytest.raises(ValueError):
        ar.allocate(owner,np.ones(3),i,j,-cost,.13)


def test_missing_or_flat_bcat_never_creates_moves(controls):
    s,rec,prior,vol,rel,columns,field,truth = controls.example()
    p = ar.Parameters()
    for val in (0.,np.nan):
        blank = np.full_like(rel,val)
        op = ar.interiors(s,blank,p)
        assert not np.any(op['confidence'] > 0)
        bank = dict(op, **ar.proposals(rec,vol,prior,s,op,columns,field,lateral.Parameters(),p))
        result = ar.resolve(s,prior,bank,p)['guarded']
        np.testing.assert_array_equal(result['xyz'],prior['xyz'])
        np.testing.assert_array_equal(result['path'],prior['path'])


def test_first_surface_and_tissue_exit(controls):
    s,rec,prior,vol,*_ = controls.example(crowded=False)
    x = prior['path']
    assert ar.valid_routes(rec,vol,x).all()
    overshoot = x.copy()
    overshoot[:,-1,2] -= .2
    assert not ar.valid_routes(rec,vol,overshoot).any()
    vol['labels'][21] = 0
    assert not ar.valid_routes(rec,vol,x).any()


def test_reject_interior_path_collisions():
    z = np.linspace(0,8,17)
    paths = np.array([np.column_stack((z*0+i, z*0, z)) for i in (0.,4.)])
    cross = paths[0:1].copy()
    cross[0,:,0] = 4*np.sin(np.pi*z/8.)
    assert ar._conflicts(dict(path=paths),dict(path=cross),np.array([0,-1])).tolist() == [0]
    assert not len(ar._conflicts(dict(path=paths),dict(path=paths[:1]),np.array([0,-1])))


def test_no_shortcut_between_disconnected_sheets(controls):
    from scipy.sparse import block_diag
    from types import SimpleNamespace
    s,*_ = controls.example()
    v = np.concatenate((s.v,s.v+[0,0,.1]))
    two = SimpleNamespace(v=v,graph=block_diag([s.graph,s.graph],format='csr'))
    dist = ar.distances(two,np.array([0]),v[[0,len(s.v)]],5.)
    assert dist[0,0] == 0 and np.isinf(dist[0,1])


def test_fallback_is_preserved_and_no_row_dropped(controls):
    s,rec,prior,vol,rel,columns,field,_ = controls.example()
    prior['reason'][0] = 'bad'
    p = ar.Parameters()
    op = ar.interiors(s,rel,p)
    bank = dict(op,**ar.proposals(rec,vol,prior,s,op,columns,field,lateral.Parameters(),p))
    result = ar.resolve(s,prior,bank,p)['guarded']
    assert not result['moved'][0] and len(result['xyz']) == len(prior['xyz'])
    np.testing.assert_allclose(result['path'][:,0],rec['nuclei_xyz'])
    np.testing.assert_allclose(result['path'][np.arange(9),result['steps']],result['xyz'])


def test_invalid_parameters():
    for kwargs in (dict(search_um=0),dict(coverage=-1.),dict(prominence=0),dict(margin=np.nan)):
        with pytest.raises(ValueError):
            ar.Parameters(**kwargs)


def test_guard_keeps_an_isolated_dark_departure(controls):
    s,rec,prior,vol,rel,columns,field,truth = controls.example(crowded=False)
    # A hypothetical proposal into the next row must leave the dark original
    # position covered. Put the candidate midway between two other endpoints.
    x = prior['path'][0:1].copy()
    x[0,:,0] += np.linspace(0.,2.5,x.shape[1])
    x[0,:,1] += np.linspace(0.,.5,x.shape[1])
    bank = dict(owner=np.full(9,-1),seed=np.array([0]),confidence=np.ones(1),
                rows=np.array([0]),target=np.array([0]),path=x,image=np.zeros(len(s.v)))
    choice = ar.guard(s,prior,bank,np.array([.01]),ar.Parameters())
    assert np.all(choice == -1)

