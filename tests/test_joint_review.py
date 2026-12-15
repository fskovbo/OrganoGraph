"""Checks for automatic wall placement and the last assignment pass."""
import numpy as np
import pandas as pd
import pytest

from organograph.segmentation import joint_fit as joint, joint_review as review
from organograph.segmentation.joint_evidence import Evidence
from test_joint_crowding import _merged
from test_bcat_polygons import honeycomb


def test_elongated_pair_splits_with_fixed_positions_independently_of_ids():
    net, owner, xyz, flags = _merged()
    table = pd.DataFrame(xyz, columns=list('xyz')).assign(
        cell_id=np.arange(len(owner)), containing_patch=owner, valid=True,
        second_layer_flag=False, projection_um=4.)
    i, j = np.flatnonzero(owner == owner[flags][0])
    fixed, after, log = review.split_elongated(net, table)
    assert log.accepted.tolist() == [True]
    renamed = table.assign(cell_id=['future_' + str(k) for k in range(len(table))])
    _, again, repeat = review.split_elongated(net, renamed)
    np.testing.assert_array_equal(after, again)
    assert repeat.wall.tolist() == log.wall.tolist()
    _, unchanged, declined = review.split_elongated(net, table.assign(second_layer_flag=True))
    assert declined.empty
    np.testing.assert_array_equal(unchanged, owner)
    assert len(fixed.cells) == len(net.cells)+1
    assert after[i] != after[j]
    actual, hits = joint.validated_index(fixed).locate(xyz)
    np.testing.assert_array_equal(actual, after)
    assert (hits == 1).all()
    np.testing.assert_array_equal(owner, table.containing_patch)


def test_ordinary_first_then_fill_remaining_destinations():
    frame = pd.DataFrame(dict(row=[0, 1, 0], target=[10, 10, 11], flagged=[False, True, False],
                              cost=[10., .01, 20.], reason='eligible'))
    assert review._select(frame.iloc[:2]) == [0]
    assert set(review._select(frame)) == {1, 2}
    assert review._select(frame.iloc[:0]) == []


def test_final_move_keeps_incumbent_respects_budget_and_avoids_occupied_vacancy():
    net = honeycomb(outer_ring=True)
    index = joint.validated_index(net)
    owner = np.array(list(net.cells))
    xyz = np.array([index.regions[c].center for c in owner])
    extra = np.flatnonzero(owner == 36)[0]
    assigned = owner.copy()
    assigned[extra] = -1
    owner[extra] = 35
    xyz[extra] = index.regions[35].center + [1., 0., 0.]
    flags = np.arange(len(owner)) == extra
    moves, log = review.vacancy_moves(net, index, owner, xyz, assigned, flags, 5.)
    assert len(moves) == 1 and moves[0].target == 36 and moves[0].row == extra
    assert log.iloc[0].flagged and log.iloc[0].clearance_um > .5
    # Moving further in is preferable to leaving the endpoint on a bright wall.
    wall = (index.regions[35].center[0]+index.regions[36].center[0])/2.
    signal = (net.geometry.surface.v[:, 0] < wall+1.25).astype(float)
    darker, _ = review.vacancy_moves(net, index, owner, xyz, assigned, flags, 5., contrast=signal)
    assert darker[0].path[-1, 0] >= wall+1.25 and darker[0].length <= 5.
    assert not review.vacancy_moves(net, index, owner, xyz, assigned, flags, 1.)[0]
    with pytest.raises(ValueError):
        review.vacancy_moves(net, index, owner, xyz, assigned, flags, -1.)
    table = pd.DataFrame(xyz, columns=['ref_x', 'ref_y', 'ref_z']).assign(
        valid=True, surface_score=(~flags).astype(float), second_layer_flag=flags)
    cloud = np.column_stack((np.arange(len(owner)), xyz, np.zeros((len(owner), 4))))
    ev = Evidence(table, cloud)
    match = joint.Assignment(assigned, ev.anchors.copy(), 0., np.zeros(len(owner)), {})
    final, extended = review.apply_moves(match, ev, cloud, moves)
    joint.validate_assignment(index, final, extended)
    np.testing.assert_array_equal(final.positions(extended)[~flags], xyz[~flags])
    np.testing.assert_array_equal(extended.flag, flags)
    assert final.owner[extra] == 36 and match.owner[extra] == -1
    with pytest.raises(ValueError):
        review.apply_moves(match, ev, cloud, moves*2)
    # A patch with an unassigned resident is not empty.
    occupied = np.append(owner, 36)
    assert not review.vacancy_moves(net, index, occupied, np.vstack([xyz, index.regions[36].center]),
                                    np.append(assigned, -1), np.append(flags, True))[0]

