"""Known thin layers, trajectory signs and abstention on a planar surface."""
from types import SimpleNamespace

import numpy as np
import pytest

from organograph.projection.membrane_tracking import (
    TrackingParameters, _folded_tracks, track_membrane_layers,
)


def scene(slope=.6, amplitude=1500.):
    n = 9
    y, x = np.indices((n, n))
    v = np.c_[x.ravel()*.2 + 4.2, y.ravel()*.2 + 4.2, np.zeros(n*n)]
    i = np.arange(n*n).reshape(n, n)[:-1, :-1].ravel()
    mesh = SimpleNamespace(v=v, f=np.r_[np.c_[i, i+1, i+n+1], np.c_[i, i+n+1, i+n]])
    normals = np.tile([0., 0., -1.], (len(v), 1))
    z, y, x = np.indices((25, 51, 51))
    depths = np.arange(0., 6.25, .25)

    def signal(x, z):
        return 200 + amplitude*np.exp(-.5*((x-5.-slope*(z-3.25))/.42)**2)

    return dict(mesh=mesh, profiles=signal(v[:, 0, None], depths), offsets_um=depths,
                normals=normals, image=signal(x*.2, z*.25), spacing_zyx=(.25, .2, .2), batch_size=33)


@pytest.mark.parametrize('slope', [-.6, .6, 1.])
def test_tracks_both_tilts_preserving_shallow_ridge_and_directions(slope):
    args = scene(slope)
    result = track_membrane_layers(**args)
    center = 40
    assert result['tracked'][center]
    offsets = result['tangent_offset_xyz_um'][center]
    np.testing.assert_allclose(offsets[:, 0], np.arange(4)*.5*slope, atol=.03)
    np.testing.assert_allclose(offsets[:, 1:], 0., atol=1e-5)
    assert result['tracked_mean'][center] > 1.4*result['normal_mean'][center]
    assert np.argmax(result['tracked_mean'][36:45]) == 4
    np.testing.assert_array_equal(result['tracked_layers'][:, 0], result['normal_layers'][:, 0])
    direction = result['direction_inward_xyz'][center]
    expected = np.array([slope, 0., 1.]) / np.hypot(slope, 1.)
    np.testing.assert_allclose(direction, np.tile(expected, (3, 1)), atol=.02)
    wall = result['membrane_normal_xyz'][center]
    np.testing.assert_allclose((direction*wall).sum(axis=1), 0., atol=1.e-6)
    np.testing.assert_allclose(np.linalg.norm(wall, axis=1), 1., atol=1.e-6)
    assert (result['two_axis_support'][center] < 1.e-5).all()


def test_stationary_wall_retains_normal_mean_and_zero_tilt():
    result = track_membrane_layers(**scene(0.))
    assert result['tracked'].all()
    np.testing.assert_allclose(result['tracked_mean'], result['normal_mean'], rtol=1.e-6)
    np.testing.assert_allclose(result['tilt_deg'], 0.)
    np.testing.assert_allclose(result['normal_layers'].mean(axis=1), result['normal_mean'])


def test_missing_stencil_ends_track_without_restarting_and_preserves_partial_step():
    args = scene()
    labels = np.ones_like(args['image'], dtype=np.uint8)
    labels[17] = 0  # depth 4.25 µm
    result = track_membrane_layers(**args, labels=labels, label_id=1)
    np.testing.assert_array_equal(result['step_valid'][40], [True, False, False])
    assert np.isnan(result['positions_xyz_um'][40, 2:]).all()
    assert np.isnan(result['direction_inward_xyz'][40, 1:]).all()
    np.testing.assert_array_equal(result['tracked_mean'], result['normal_mean'])


def test_flat_or_unobserved_signal_never_produces_a_direction():
    args = scene(amplitude=0.)
    args['profiles'][0] = np.nan
    result = track_membrane_layers(**args)
    assert not result['tracked'].any()
    assert np.isnan(result['direction_inward_xyz']).all()
    assert np.isnan(result['tracked_mean'][0])
    np.testing.assert_array_equal(result['tracked_mean'][1:], 200.)


def test_collapse_rejects_later_steps_and_invalid_layer_settings_raise():
    args = scene()
    mesh = args['mesh']
    path = np.repeat(mesh.v[:, None], 4, axis=1)
    path[40, 2] = path[41, 2]
    np.testing.assert_array_equal(_folded_tracks(mesh, path)[40], [False, False, True, True])
    with pytest.raises(ValueError):
        track_membrane_layers(**args, parameters=TrackingParameters(layer_um=.4))


def ridge_reference(args, starts):
    from organograph.projection.adaptive import _variable_mean
    mean = _variable_mean(args['profiles'], args['offsets_um'], starts)
    return dict(start=starts, mean=mean, fallback=np.zeros(len(starts), bool))


def test_fractional_ridge_starts_keep_each_anchors_depth_and_wall_direction():
    args = scene(.6)
    starts = np.linspace(2.85, 3.42, len(args['profiles']))
    ridge = ridge_reference(args, starts)
    result = track_membrane_layers(**args, ridge=ridge)
    np.testing.assert_array_equal(result['edges_um'][:, 0], starts)
    np.testing.assert_allclose(result['normal_layers'].mean(axis=1), ridge['mean'])
    np.testing.assert_array_equal(result['normal_mean'], ridge['mean'])
    np.testing.assert_allclose(result['positions_xyz_um'][:, 0, 2], starts+.25)
    np.testing.assert_allclose(result['positions_xyz_um'][:, 0, :2], args['mesh'].v[:, :2])
    np.testing.assert_allclose(result['tangent_offset_xyz_um'][40, :, 0], np.arange(4)*.3, atol=.03)
    assert result['tracked_mean'][40] > result['normal_mean'][40]


def test_ridge_selection_fallback_and_tracking_failure_have_distinct_baselines():
    args = scene()
    starts = np.full(len(args['profiles']), 2.64)
    starts[0] = 3.
    ridge = ridge_reference(args, starts)
    ridge['fallback'][0] = True
    result = track_membrane_layers(**args, ridge=ridge)
    assert result['ridge_fallback'][0] and not result['eligible'][0]
    assert np.isnan(result['direction_inward_xyz'][0]).all()
    assert result['tracked_mean'][0] == ridge['mean'][0]
    assert result['tracked'][40]
    labels = np.zeros_like(args['image'], dtype=np.uint8)
    failed = track_membrane_layers(**args, ridge=ridge, labels=labels, label_id=1)
    assert not failed['tracked'].any()
    assert failed['eligible'][40] and not failed['ridge_fallback'][40]
    np.testing.assert_array_equal(failed['tracked_mean'], ridge['mean'])
    with pytest.raises(ValueError, match='2 µm'):
        track_membrane_layers(**args, ridge=ridge, parameters=TrackingParameters(layers=3))


def test_fractional_integration_matches_cached_grid_with_zero_shift():
    args = scene(0.)
    # A nonlinear change in brightness makes a shifted quadrature grid detectable.
    coeff = 1. + (args['offsets_um'] - 3.5)**2
    args['image'] *= coeff[:, None, None]
    args['profiles'] *= coeff
    starts = np.linspace(1.3, 4., len(args['profiles']))
    ridge = ridge_reference(args, starts)
    result = track_membrane_layers(**args, ridge=ridge)
    assert result['tracked'].all()
    np.testing.assert_allclose(result['tracked_layers'], result['normal_layers'], rtol=2e-6)
    np.testing.assert_allclose(result['tracked_mean'], ridge['mean'], rtol=2e-6)
    wrong = dict(ridge, mean=ridge['mean'] + 100.)
    with pytest.raises(ValueError, match='disagree'):
        track_membrane_layers(**args, ridge=wrong)
