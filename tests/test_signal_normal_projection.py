import numpy as np
import pytest

from organograph.projection.normal_signal import (
    project_signal_started_normal_mean, reduce_signal_started_profiles,
)
from test_volume_projection import box


def test_minimum_skip_delayed_onset_inclusive_cap_and_no_signal():
    t = np.arange(0., 12.01, .25)
    profiles = np.stack([np.where(t >= onset, 10., 0.) for onset in (0., 6., 10., 10.25)])
    profiles[:, t < 3] = 1000  # Messy bright outer signal must be ignored.
    before = profiles.copy()
    p = reduce_signal_started_profiles(profiles, t, signal_threshold=5.)
    np.testing.assert_array_equal(p["start_depth_um"], [3, 6, 10, np.inf])
    np.testing.assert_array_equal(p["end_depth_um"], [5, 8, 12, np.inf])
    np.testing.assert_allclose(p["mean"][:3], 10)
    np.testing.assert_allclose(p["coverage"][:3], 1)
    assert np.isnan(p["mean"][3]) and p["sample_count"][3] == 0
    np.testing.assert_array_equal(p["status_code"], [0, 0, 0, 1])
    np.testing.assert_array_equal(profiles, before)


def test_threshold_locates_start_but_dim_samples_still_contribute():
    # Integral of the piecewise-linear [10, 0, 2] profile is 6 over 2 µm.
    t = np.arange(8.)
    y = np.array([[999., 999., 999., 10., 0., 2., 999., 999.]])
    p = reduce_signal_started_profiles(y, t, signal_threshold=5., max_start_depth_um=5.)
    assert p["start_depth_um"][0] == 3
    assert p["mean"][0] == pytest.approx(3.)
    assert p["coverage"][0] == 1


def test_gap_stops_integration_and_single_sample_has_no_measured_length():
    t = np.arange(8.)
    y = np.array([[np.nan, np.nan, 0., 10., 20., np.nan, 999., 999.],
                  [np.nan, np.nan, 0., 10., np.nan, 999., 999., 999.]])
    p = reduce_signal_started_profiles(y, t, signal_threshold=5.,
                                       max_start_depth_um=3., integration_depth_um=4.)
    np.testing.assert_array_equal(p["signal_found"], True)
    assert p["mean"][0] == 15 and np.isnan(p["mean"][1])
    np.testing.assert_allclose(p["coverage"], [.25, 0.])
    np.testing.assert_array_equal(p["sample_count"], [2, 1])
    np.testing.assert_array_equal(p["status_code"], [0, 2])


def test_off_grid_integration_end_uses_linear_interpolation():
    t = np.unique(np.r_[np.arange(0., 6.01, .25), 3.1, 4.2, 5.57])
    p = reduce_signal_started_profiles((10 + 3 * t)[None, :], t, signal_threshold=0.,
                                       min_start_depth_um=3.1, max_start_depth_um=4.2,
                                       integration_depth_um=1.37)
    assert p["mean"][0] == pytest.approx(10 + 3 * (3.1 + 1.37 / 2))
    assert p["coverage"][0] == pytest.approx(1.)


def test_sample_thresholds_and_zero_minimum_depth():
    t = np.arange(5.)
    y = np.full((2, 5), 10.)
    thresholds = np.array([[5., 5., 5., 5., 5.], [15., 15., 5., 15., 15.]])
    p = reduce_signal_started_profiles(y, t, signal_threshold=thresholds,
                                       min_start_depth_um=0., max_start_depth_um=2.)
    np.testing.assert_array_equal(p["start_depth_um"], [0., 2.])
    np.testing.assert_array_equal(p["mean"], 10.)


@pytest.mark.parametrize("minimum,maximum,extent", [(-1, 10, 2), (11, 10, 2), (3, 10, 0), (3, np.inf, 2)])
def test_invalid_depth_controls_rejected(minimum, maximum, extent):
    with pytest.raises(ValueError, match="require 0 <="):
        reduce_signal_started_profiles(np.ones((1, 13)), np.arange(13.), signal_threshold=0.,
                                       min_start_depth_um=minimum, max_start_depth_um=maximum,
                                       integration_depth_um=extent)


def test_anisotropic_translated_linear_volume_and_irregular_search_bounds():
    z, y, x = np.indices((40, 50, 60))
    image = (2 * x + 3 * y + 5 * z).astype(np.uint16)
    spacing = np.array([.8, .5, .25])
    origin = np.array([10., -4., 30.])
    mesh = box(origin + [4, 6, 8], origin + [10, 16, 20], top_center=True)
    vertices_before, faces_before = mesh.v.copy(), mesh.f.copy()
    image_before = image.copy()
    p = project_signal_started_normal_mean(
        mesh, image, spacing_zyx=spacing, origin_xyz=origin, signal_threshold=0.,
        min_start_depth_um=.3, max_start_depth_um=.9, integration_depth_um=1.37,
        return_profiles=True,
    )
    coefficient = np.array([2., 3., 5.])
    base = ((mesh.v - origin) / spacing[::-1]) @ coefficient
    slope = (-p["normals_xyz"] / spacing[::-1]) @ coefficient
    np.testing.assert_allclose(p["mean"], base + (.3 + 1.37 / 2) * slope, atol=2e-5)
    np.testing.assert_allclose(p["coverage"], 1.)
    np.testing.assert_array_equal(mesh.v, vertices_before)
    np.testing.assert_array_equal(mesh.f, faces_before)
    np.testing.assert_array_equal(image, image_before)


def test_per_slice_threshold_is_interpolated_at_sample_z():
    # Top-centre ray: z=20-t, threshold=2*z-20. Constant signal 10
    # equals threshold at t=5, then first exceeds it at t=5.25.
    image = np.full((25, 25, 25), 10, dtype=np.uint16)
    mesh = box([3, 3, 2], [21, 21, 20], top_center=True)
    p = project_signal_started_normal_mean(
        mesh, image, spacing_zyx=(1, 1, 1), signal_threshold=2 * np.arange(25.) - 20,
    )
    assert p["start_depth_um"][8] == 5.25
    assert p["end_depth_um"][8] == 7.25
    assert p["mean"][8] == 10


def test_initial_label_gap_and_no_resumption_at_other_lumen_wall():
    image = np.full((25, 25, 25), 10, dtype=np.uint16)
    labels = np.zeros_like(image, dtype=np.uint8)
    labels[12:15] = 1  # Entry near depth 6; leave near depth 9.
    labels[:10] = 1  # Separate wall beyond the gap: must not enter integration.
    image[:10] = 1000
    mesh = box([3, 3, 2], [21, 21, 20], top_center=True)
    p = project_signal_started_normal_mean(
        mesh, image, spacing_zyx=(1, 1, 1), signal_threshold=5.,
        labels_zyx=labels, label_id=1, integration_depth_um=6., return_profiles=True,
    )
    assert 5.5 <= p["start_depth_um"][8] <= 6
    assert p["mean"][8] == 10
    assert 0 < p["coverage"][8] < 1
    assert np.isnan(p["profiles"][8, p["offsets_um"] >= 9]).all()


def test_shallow_fallback_preserves_dim_measurements_and_delayed_starts():
    t = np.arange(0., 12.01, .25)
    values = np.stack([1 + .1 * t, np.zeros(len(t)), np.where(t >= 6., 10., 0.),
                       np.where(t > 10., 1000., 2.)])
    strict = reduce_signal_started_profiles(values, t, signal_threshold=5.)
    p = reduce_signal_started_profiles(values, t, signal_threshold=5., no_signal_policy="minimum_band")
    np.testing.assert_array_equal(p['signal_found'], [False, False, True, False])
    np.testing.assert_array_equal(p['fallback_used'], [True, True, False, True])
    np.testing.assert_allclose(p['mean'], [1.4, 0., strict['mean'][2], 2.])
    np.testing.assert_array_equal(p['start_depth_um'], [3., 3., 6., 3.])
    np.testing.assert_array_equal(p['end_depth_um'], [5., 5., 8., 5.])
    np.testing.assert_array_equal(p['status_code'], [3, 3, 0, 3])
    np.testing.assert_allclose(p['coverage'], 1.)


def test_shallow_fallback_does_not_invent_missing_or_zero_length_measurements():
    t = np.arange(0., 12.01, .25)
    values = np.full((3, len(t)), np.nan)
    values[1, t == 4.] = 1.  # A single point is not a measured interval.
    values[2, t >= 6.] = 1.  # Do not extend fallback beyond its requested 3–5 band.
    p = reduce_signal_started_profiles(values, t, signal_threshold=5., no_signal_policy="minimum_band")
    assert np.isnan(p['mean']).all()
    assert not p['fallback_used'].any()
    assert np.isinf(p['start_depth_um']).all()


def test_shallow_fallback_allows_leading_mask_gap_and_reports_partial_support():
    t = np.arange(0., 12.01, .25)
    values = np.full((1, len(t)), np.nan)
    values[0, (t >= 4.) & (t <= 4.5)] = 2.
    p = reduce_signal_started_profiles(values, t, signal_threshold=5., no_signal_policy="minimum_band")
    assert p['mean'][0] == 2.
    assert p['fallback_used'][0]
    assert p['coverage'][0] == .25


def test_shallow_fallback_stops_at_first_exit():
    t = np.arange(0., 12.01, .25)
    values = np.full((1, len(t)), np.nan)
    values[0, (t >= 3.) & (t <= 3.5)] = 1.
    values[0, (t >= 4.) & (t <= 5.)] = 4.
    p = reduce_signal_started_profiles(values, t, signal_threshold=5., no_signal_policy="minimum_band")
    assert p['mean'][0] == 1.
    assert p['coverage'][0] == .25


def test_normal_sampler_forwards_fallback_policy():
    mesh = box([3, 3, 2], [21, 21, 20], top_center=True)
    p = project_signal_started_normal_mean(
        mesh, np.full((25, 25, 25), 2.), spacing_zyx=(1, 1, 1), signal_threshold=5.,
        no_signal_policy="minimum_band",
    )
    assert p['fallback_used'][8] and not p['signal_found'][8]
    assert p['mean'][8] == 2.
