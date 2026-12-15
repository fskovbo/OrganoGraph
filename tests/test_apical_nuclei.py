"""Controlled oblique walls and guardrails for apical nucleus tracking."""
import numpy as np
import pytest

from organograph.projection import apical_nuclei as tracker
from organograph.projection.apical import project_nuclei
from test_volume_projection import box


def _example(slope=.4, rows=None):
    origin = np.array([3., 12., -8.])
    spacing = np.array([.5, .3, .25])
    z, y, x = np.indices((51, 101, 121))*spacing[:, None, None, None]
    local = x - 15. - slope*(19.-z)
    wall = np.exp(-((abs(local)-2.4)/.45)**2) + np.exp(-((abs(y-15.)-2.5)/.5)**2)
    image = (1000.+4000.*wall).astype(np.uint16)
    labels = ((z > 7.) & (z < 24.)).astype(np.uint8)*22
    mesh = box(origin+[1., 1., 2.], origin+[29., 29., 7.])
    xyz = origin + np.array(rows if rows is not None else [[15., 15., 19.]])
    rec = dict(vertices=mesh.v, faces=mesh.f, sample_xyz=mesh.v, sample_faces=mesh.f,
               nuclei_xyz=xyz, **project_nuclei(mesh, xyz))
    volume = dict(image=image, labels=labels, label_id=22, spacing_zyx=spacing, origin_xyz=origin)
    guide = np.zeros((3, 30, 34, 34))
    guide[2] = -1.
    return rec, volume, guide


@pytest.mark.parametrize('slope', [-.4, .4])
def test_follow_tilted_cell(slope):
    rec, volume, direction = _example(slope)
    p = tracker.Parameters()
    geometry = tracker.trace(rec, volume, direction, p, membranes=False)
    flow = tracker.trace(rec, volume, direction, p)
    _, tracked = tracker.refine(rec, volume, flow, np.zeros(8), p)
    end = rec['projected_xyz'][0, 0] + slope*12.
    assert abs(flow['xyz'][0, 0]-end) < abs(geometry['xyz'][0, 0]-end)
    assert abs(tracked['xyz'][0, 0]-end) < 1.5
    assert tracker.wall_exposure(volume, tracked['path'])[0, 0] < tracker.wall_exposure(volume, geometry['path'])[0, 0]
    assert tracked['reason'][0] == 'hit'
    np.testing.assert_allclose(tracked['xyz'][0, 2], -1.)
    np.testing.assert_allclose(tracked['path'][0, tracked['steps'][0]], tracked['xyz'][0])


def test_blank_stack_debris_and_coincident_nuclei():
    rec, volume, direction = _example(rows=[[15., 15., 19.], [15., 15., 19.]])
    p = tracker.Parameters()
    volume['image'][:] = 700
    volume['image'][volume['labels'] == 0] = 65535
    result = tracker.trace(rec, volume, direction, p)
    np.testing.assert_equal(result['flow_support'], [0., 0.])
    _, refined = tracker.refine(rec, volume, result, np.full(8, np.nan), p)
    np.testing.assert_allclose(refined['xyz'], rec['projected_xyz'])
    assert not refined['tie_changed'].any()


def test_length_limit_inside_and_failed_paths_keep_source_rows():
    rec, volume, direction = _example(rows=[[15., 15., 19.], [15., 15., 6.]])
    p = tracker.Parameters(max_length_um=3.)
    result = tracker.trace(rec, volume, direction, p)
    np.testing.assert_array_equal(result['reason'], ['length limit', 'near or inside lumen'])
    np.testing.assert_allclose(result['path'][:, 0], rec['nuclei_xyz'])
    np.testing.assert_allclose(result['path'][:, 1], rec['projected_xyz'])
    assert np.isnan(result['path'][:, 2:]).all()
    result = tracker.trace(rec, volume, direction*0, p)
    assert result['reason'][0] == 'no depth gradient'
    volume['labels'][:] = 0
    assert tracker.trace(rec, volume, direction, p)['reason'][0] == 'left tissue'


def test_depth_gradient_and_missing_lumen():
    labels = np.zeros((41, 41, 41), np.uint8)
    labels[3:-3, 3:-3, 3:-3] = 1
    labels[15:-15, 15:-15, 15:-15] = 0
    p = tracker.Parameters()
    guide = tracker.tissue_direction(labels, 1, np.ones(3), p)
    assert guide[0, 21, 21, 10] > 0 and guide[2, 32, 21, 21] < 0
    labels[15:-15, 15:-15, 15:-15] = 1
    with pytest.raises(ValueError, match='lumen'):
        tracker.tissue_direction(labels, 1, np.ones(3), p)
    with pytest.raises(ValueError):
        tracker.Parameters(step_um=0.)


def test_tie_break_requires_supported_alternative():
    xyz = np.array([[0., 0., 0.], [0., 0., 0.], [0., 0., 0.], [2., 0., 0.]])
    args = (xyz, np.array([0, 1, 0, 0]), np.array([.1, 0., .02, .04]))
    choice = np.array([2, 1])
    opt = tracker._separate(*args, np.zeros(4), choice, .09)
    np.testing.assert_array_equal(opt, [3, 1])
    for end, weight in [(np.ones(4), .09), (np.zeros(4), 0.)]:
        np.testing.assert_array_equal(tracker._separate(*args, end, choice, weight), choice)

