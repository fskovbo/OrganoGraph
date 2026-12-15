"""Residual splits use geometry and projected positions only."""
import numpy as np
import pandas as pd
import pytest

from organograph.segmentation import bcat_polygons as poly, joint_crowding as crowding
from organograph.segmentation import joint_fit as joint
from organograph.segmentation.joint_evidence import Evidence
from test_bcat_polygons import honeycomb


def _merged():
    truth = honeycomb(outer_ring=True)
    truth.set_area_targets()
    index = joint.validated_index(truth)
    points = np.array([v.center for v in index.regions.values()])
    edge = next(e for e, neighbors in truth.edges().items() if set(neighbors) == {35, 36})
    broken, _ = poly.merge_proposal(truth, edge)
    broken.evidence = np.zeros_like(truth.evidence)
    owner, hits = joint.validated_index(broken).locate(points)
    assert (hits == 1).all()
    flags = np.zeros(len(owner), dtype=bool)
    flags[list(index.regions).index(36)] = True
    return broken, owner, points, flags


def test_dim_large_patch_with_deep_extra_gets_two_occupied_children():
    net, owner, points, flags = _merged()
    fixed, after, log = crowding.refine(net, owner, points, flags, np.ones(len(points)))
    assert log.accepted.sum() == 1 and not log.iloc[0].supported
    assert len(set(after)) == len(points)
    assert len(fixed.cells) == len(net.cells)+1
    assert not poly.crossing_edges(fixed)
    for k in net.used_corners():
        np.testing.assert_array_equal(net.xyz[k], fixed.xyz[k])
    actual, hits = joint.validated_index(fixed).locate(points)
    np.testing.assert_array_equal(actual, after)
    assert (hits == 1).all()
    table = pd.DataFrame(points, columns=list('xyz')).assign(
        cell_id=np.arange(len(points)), containing_patch=owner, assigned_patch=np.where(flags, -1, owner),
        assignment_cost=0., surface_move_um=0., valid=True, surface_score=(~flags).astype(float),
        second_layer_flag=flags, ref_x=points[:, 0], ref_y=points[:, 1], ref_z=points[:, 2])
    ev = Evidence(table, np.column_stack((table.cell_id, points, np.zeros((len(points), 4)))))
    matched = crowding.match_children(fixed, ev, table, after, joint.JointParameters())
    np.testing.assert_array_equal(matched.owner, after)
    np.testing.assert_array_equal(matched.positions(ev), points)
    np.testing.assert_array_equal(ev.flag, flags)


def test_flagged_nucleus_far_below_surface_requires_ridge():
    net, owner, points, flags = _merged()
    fixed, after, log = crowding.refine(net, owner, points, flags, np.where(flags, 18., 5.))
    assert not log.accepted.any() and fixed.cells == net.cells
    assert log.iloc[0].needs_ridge
    np.testing.assert_array_equal(after, owner)


def test_close_projections_do_not_justify_a_split_even_in_a_large_parent():
    net, owner, points, flags = _merged()
    a, b = np.flatnonzero(owner == owner[flags][0])
    points[[a, b]] = points[[a, b]].mean(axis=0)+np.array([[-1., 0, 0], [1., 0, 0]])
    fixed, after, log = crowding.refine(net, owner, points, flags, np.ones(len(points)))
    assert not log.accepted.any() and fixed.cells == net.cells
    np.testing.assert_array_equal(after, owner)


def test_normal_cell_with_depth_conflict_and_no_ridge_stays_intact():
    net = honeycomb(outer_ring=True)
    net.set_area_targets()
    net.evidence[:] = 0.
    centers = np.array([v.center for v in joint.validated_index(net).regions.values()])
    owner = np.array(list(net.cells)+[35])
    positions = np.vstack([centers, centers[list(net.cells).index(35)]])
    positions[owner == 35, 0] += [-2., 2.]
    flags = np.arange(len(positions)) == len(centers)
    fixed, after, log = crowding.refine(net, owner, positions, flags, np.ones(len(owner)))
    assert not log.accepted.any() and fixed.cells == net.cells
    np.testing.assert_array_equal(after, owner)
    with pytest.raises(ValueError):
        crowding.CrowdingParameters(min_separation=0.)



def test_recheck_children_for_three_merged_cells():
    net, _, points, flags = _merged()
    edge = next(e for e, neighbors in net.edges().items() if set(neighbors) == {35, 37})
    net, _ = poly.merge_proposal(net, edge)
    owner, hits = joint.validated_index(net).locate(points)
    assert (hits == 1).all()
    fixed, after, log = crowding.refine(net, owner, points, np.zeros_like(flags), np.ones(len(points)))
    assert log.accepted.all() and log['count'].tolist() == [3, 2]
    assert log.root.nunique() == 1 and len(set(after)) == len(points)
    assert not poly.crossing_edges(fixed)
    actual, hits = joint.validated_index(fixed).locate(points)
    np.testing.assert_array_equal(actual, after)
    assert (hits == 1).all()
