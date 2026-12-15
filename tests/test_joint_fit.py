"""Checks for joint fitting without experimental data or TIFF access."""
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from organograph.segmentation import bcat, bcat_polygons as poly
from organograph.segmentation import joint_evidence as evidence
from organograph.segmentation import joint_fit as joint
from organograph.segmentation import joint_topology as topology
from test_bcat_polygons import honeycomb
from test_bcat_segmentation import plane, synthetic


def test_mesh_compactness_matches_full_recomputation():
    mesh = plane()
    fields, labels = synthetic(mesh)
    graph = bcat.SurfaceGraph(mesh)
    strength = (fields['equalized'] - 100.) / 900.
    p = bcat.FitParameters(shape_index_penalty=.09)
    fitted, history = bcat.refine_partition(graph, labels, strength, p)
    assert sum(t['moves'] for t in history) > 0
    assert np.all(np.diff([t['energy'] for t in history]) <= 1.e-9)
    _, fresh = bcat.refine_partition(graph, fitted, strength, p, passes=0)
    assert history[-1]['energy'] == pytest.approx(fresh[0]['energy'])
    _, previous = bcat.refine_partition(graph, fitted, strength, bcat.FitParameters(), passes=0)
    assert fresh[0]['energy'] > previous[0]['energy']


def test_shape_index_and_area_targets():
    net = honeycomb()
    net.set_area_targets()
    c = next(iter(net.cells))
    net.p = replace(net.p, geometry_weight=.45)
    regular = net.cell_shape(c)
    assert regular['shape_index'] == pytest.approx(np.sqrt(8*np.sqrt(3)))
    other = net.clone()
    for k in net.cells[c]:
        other.xyz[k] = net.xyz[k] * [2., .5, 1.]
    stretched = other.cell_shape(c)
    assert regular['area'] == pytest.approx(stretched['area'])
    assert regular['shape_index'] < stretched['shape_index']
    assert regular['cost'] < stretched['cost']
    other.p = replace(other.p, geometry_weight=1.25)
    assert stretched['cost'] < other.cell_shape(c)['cost']
    other.area_targets[c] = 123.
    assert other.area_targets[c] != net.area_targets[c]


def test_assignment_matches_exhaustive_search_with_vacancies():
    rng = np.random.default_rng(411)
    rows = (2, 4, 8, 11)
    patches = (0, 3, 5)
    for _ in range(25):
        options = {c: {i: (rng.uniform(0, 6), 0) for i in rows if rng.random() < .6} for c in patches}
        miss = {i: rng.uniform(.25, 4) for i in rows}
        empty = rng.uniform(.2, 2)
        def score(a):
            return sum(options[c][i][0] for c, i in a.items()) + empty*(3-len(a)) + sum(
                miss[i] for i in set(rows)-set(a.values()))
        choices = product(*[[-1, *options[c]] for c in patches])
        possible = [dict((c, i) for c, i in zip(patches, picks) if i >= 0)
                    for picks in choices if len(set(picks)-{-1}) == sum(i >= 0 for i in picks)]
        assignment, cost = joint.partial_matching(rows, options, miss, empty)
        assert score(assignment) == pytest.approx(min(map(score, possible)))
        assert cost == pytest.approx(score(assignment))
    assert joint.partial_matching([], {4: {}}, {}, 2.) == ({}, 2.)


def test_displaced_chain_depth_review_and_protected_assignments():
    p = joint.JointParameters()
    score = evidence.surface_score(np.array([1., 1., 1., 1.76, np.nan]), evidence.EvidenceParameters())
    assert score[3] < score[4] == .5
    ev = SimpleNamespace(score=score, valid=np.array([True]*4+[False]),
                         flag=np.array([False]*3+[True, False]), anchors=np.arange(5))
    options = {4: {0: (.3, 0), 1: (.2, 1)}, 6: {1: (.5, 5), 2: (.2, 2)},
               9: {2: (.8, 6)}, 11: {3: (2.5, 3), 4: (0., 4)}}
    a = joint.solve(options, ev, p)
    assert a.owner.tolist() == [4, 6, 9, 11, -1]
    assert a.choice.tolist() == [0, 5, 6, 3, 4]
    b = joint.solve(options, ev, p, locked={4: 1})
    assert b.owner[0] == -1 and b.owner[1] == 4 and b.owner[3] == 11
    with pytest.raises(ValueError):
        joint.solve(options, ev, p, locked={9: 0})


def test_path_cost_preserves_reference_and_penalizes_crossing():
    field = np.zeros((7, 33, 33))
    traces = dict(levels=np.arange(7)[None], stages=['polish', 'extended'],
                  uv=np.zeros((1, 2, 7, 2)), axis=np.array([[1., 0.]]), wall=np.full((1, 7), -.5))
    costs = evidence.volume_penalty(field, traces, 0, np.array([[0., 0.], [1., 0.], [-1., 0.]]), .25)
    assert costs[0] == 0.
    assert 0 < costs[1] < costs[2]


def test_contraction_and_both_resolutions_of_a_four_way_junction():
    net = honeycomb()
    net.set_area_targets()
    edge = min((e for e, cs in net.edges().items() if len(cs) == 2),
               key=lambda e: np.linalg.norm(np.mean([net.xyz[k] for k in e], axis=0)[:2]-[16, 16]))
    initial = tuple(sorted(net.edges()[edge]))
    mid, k, opposite = topology.contract(net, edge)
    assert len(mid.used_corners()) == len(net.used_corners())-1
    assert set(topology.opposite_pairs(mid, k)[1]) == {initial, opposite}
    restored, _ = topology.insert_junction(mid, k, initial)
    flipped, wall = topology.t1(net, edge)
    def neighbors(graph):
        return {tuple(sorted(cs)) for cs in graph.edges().values() if len(cs) == 2}
    assert neighbors(restored) == neighbors(net)
    assert neighbors(flipped) == neighbors(net)-{initial} | {opposite}
    assert tuple(sorted(flipped.edges()[wall])) == opposite
    for test in (mid, restored, flipped):
        assert len(test.used_corners()) - len(test.edges()) == len(net.used_corners()) - len(net.edges())
        assert not poly.crossing_edges(test)
        assert all(test.cell_shape(c)['valid'] for c in test.cells)
    merged, data = poly.merge_proposal(net, edge)
    assert set(merged.area_targets) == set(merged.cells)
    rebuilt, _ = poly.split_proposal(merged, data['cell_a'], 0, 4)
    assert set(rebuilt.area_targets) == set(rebuilt.cells)


@pytest.mark.parametrize('param', [{'margin_um': 0.}, {'min_gain': -.5}, {'edit_penalty': -1.},
                                  {'topology_rounds': 0}, {'corner_steps': ()}, {'depth_ratio': 1.},
                                  {'side_penalty': np.nan}, {'trials_per_kind': 1.5}])
def test_bad_joint_parameters(param):
    with pytest.raises(ValueError):
        joint.JointParameters(**param)


def test_joint_search_recovers_missing_divider_and_respects_depth_and_locks():
    import pandas as pd

    truth = honeycomb()
    truth.set_area_targets()
    p = joint.JointParameters()
    truth.p = replace(truth.p, geometry_weight=p.geometry_weight, side_penalty=p.side_penalty)
    reference = joint.validated_index(truth)
    centers = np.array([v.center for v in reference.regions.values()])
    table = pd.DataFrame(centers, columns=['ref_x', 'ref_y', 'ref_z'])
    table = table.assign(valid=True, surface_score=1., second_layer_flag=False)
    cloud = np.column_stack((np.arange(len(table)), centers, np.zeros((len(table), 4))))
    ev = evidence.Evidence(table, cloud)
    edge = min((e for e, cs in truth.edges().items() if len(cs) == 2),
               key=lambda e: np.linalg.norm(np.mean([truth.xyz[k] for k in e], axis=0)[:2]-[16, 16]))
    broken, info = poly.merge_proposal(truth, edge)
    result, index = joint.fixed_assignment(broken, ev, p)
    assert (result.owner < 0).sum() == 1
    cell = info['cell_a']
    queue, seeds = topology.proposals(broken, index, result, ev, {}, p)
    assert ('split', cell) in [q[1:] for q in queue]
    trial = topology.propose('split', cell, broken, index, seeds, ev)
    with pytest.raises(ValueError, match='Protected'):
        topology._evaluate(broken, trial, index, result, ev,
                           {cell: result.residents()[cell]}, p, p.edit_penalty)
    update, gain, actual = topology._evaluate(broken, trial, index, result, ev, {}, p, p.edit_penalty)
    assert gain >= p.min_gain
    fixed, regions, matches, _ = update
    assert (matches.owner >= 0).all() and len(fixed.cells) == len(truth.cells)
    joint.validate_assignment(regions, matches, ev)
    assert actual == pytest.approx(joint.energy(broken, result, p)['total']
                                  - joint.energy(fixed, matches, p, 1)['total'])
    # Erase the local divider and mark one of the two inputs as a deep nucleus.
    # This leaves a single reliable seed, insufficient to invent a missing wall.
    broken.evidence = np.zeros_like(broken.evidence)
    table.loc[seeds[cell][1], ['second_layer_flag', 'surface_score']] = [True, .04]
    deep = evidence.Evidence(table, cloud)
    rematched, index = joint.fixed_assignment(broken, deep, p)
    _, filtered = topology.proposals(broken, index, rematched, deep, {}, p)
    assert len(filtered[cell]) == 1
    with pytest.raises(ValueError, match='No supported divider'):
        topology.propose('split', cell, broken, index, filtered, deep)


@pytest.mark.parametrize('paired', [False, True])
def test_preassignment_splits_recover_erased_hexagon_walls_with_fixed_nuclei(paired):
    import pandas as pd
    from organograph.segmentation import joint_splits

    truth = honeycomb(outer_ring=True)
    truth.set_area_targets()
    index = joint.validated_index(truth)
    centers = np.array([v.center for v in index.regions.values()])
    nuclei = pd.DataFrame(centers, columns=['ref_x', 'ref_y', 'ref_z'])
    nuclei = nuclei.assign(valid=True, surface_score=1., second_layer_flag=False)
    cloud = np.column_stack((np.arange(len(nuclei)), centers, np.zeros((len(nuclei), 4))))
    broken = truth.clone()
    broken.evidence = truth.evidence.copy()
    vertices = broken.geometry.surface.v
    # In the paired case the two long cells now share one side where there
    # used to be three. Both initially look like acceptable seven-sided cells.
    pairs = [{35, 36}, {43, 44}] if paired else [{35, 36}]
    for pair in pairs:
        edge = next(e for e, neighbors in broken.edges().items() if set(neighbors) == pair)
        broken, _ = poly.merge_proposal(broken, edge)
        a,b = (truth.xyz[k] for k in edge)
        d = b-a
        t = (vertices-a) @ d / (d @ d)
        distance = np.linalg.norm(vertices-a-t[:,None]*d, axis=1)
        broken.evidence[(distance < .9) & (t > .05) & (t < .95)] = 0.
    if paired:
        assert len(broken.cells[35]) == len(broken.cells[43]) == 7
    start = joint.validated_index(broken)
    fixed, log, _ = joint_splits.refine(broken, start, evidence.Evidence(nuclei, cloud))
    accepted = log.loc[log.accepted.astype(bool)]
    assert len(accepted) == len(pairs)
    assert accepted.paired.eq(paired).all() and accepted.dim.all()
    assert len(fixed.cells) == len(truth.cells)
    assert all(len(cycle) == 6 for cycle in fixed.cells.values())
    assert not poly.crossing_edges(fixed)
    for k in broken.used_corners():
        np.testing.assert_array_equal(fixed.xyz[k], broken.xyz[k])
    owners, hits = joint.validated_index(fixed).locate(centers)
    assert (hits == 1).all() and len(set(owners)) == len(centers)
    # A deep extra does not provide a second seed. No split should survive.
    for pair in pairs:
        nuclei.loc[list(index.regions).index(max(pair)), 'second_layer_flag'] = True
    unchanged, log, changed = joint_splits.refine(broken, start, evidence.Evidence(nuclei, cloud))
    assert not changed and not log.accepted.any() and unchanged.cells == broken.cells


def test_review_borders_distinguish_occupancy_from_assignment():
    import pandas as pd
    from organograph.plotting.joint_fit import _review_borders

    # Patch 20 contains an unassigned projection. One of the two projections
    # inside patch 10 is flagged. Their shared wall is shorter than one stripe.
    group = dict(patches=pd.DataFrame(dict(cell_id=[10,20,30,40], inside_count=[2,1,1,1],
                                           ordinary_inside=[1,1,1,1], vacant=[False,True,False,False])),
                 edges=pd.DataFrame(dict(edge_id=[5,6,7,8], cell_a=[10,10,20,30], cell_b=[20,30,40,40])),
                 ids=np.array([5,6,7,8]),
                 raised=np.array([[[0.,i,0.],[.6,i,0.]] for i in range(4)]))
    normal, many, vacant, crowded = _review_borders(group)
    assert crowded.tolist() == [True,False,False,False]
    assert set(normal[:,0,1]) == {3}
    assert set(many[:,0,1]) == {0,1} and set(vacant[:,0,1]) == {0,2}
    np.testing.assert_allclose(many[-1,1], vacant[-1,0])
    normal, many, vacant, crowded = _review_borders(group, include_flagged=False)
    assert not crowded.any() and not len(many)
    assert set(normal[:,0,1]) == {1,3} and set(vacant[:,0,1]) == {0,2}
