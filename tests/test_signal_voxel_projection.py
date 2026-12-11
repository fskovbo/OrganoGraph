import numpy as np
import pytest

from organograph.projection.voxel import estimate_slice_background, project_signal_started_voxel_mean
from test_volume_projection import box


def sparse_volume(samples):
    image = np.zeros((22, 22, 22), dtype=np.uint16)
    labels = np.zeros_like(image)
    for z, y, x, value in samples:
        image[z, y, x], labels[z, y, x] = value, 31
    return image, labels


def project(samples, **kwargs):
    image, labels = sparse_volume(samples)
    return project_signal_started_voxel_mean(
        box([1, 1, 1], [20, 20, 20]), image, spacing_zyx=(1, 1, 1),
        signal_threshold=kwargs.pop('signal_threshold', 10), labels_zyx=labels, label_id=31,
        max_start_depth_um=kwargs.pop('max_start_depth_um', 10), inward_extent_um=2, **kwargs)


def test_mean_includes_dark_voxels_after_signal_but_excludes_background_before_it():
    r = project([(2, 2, 2, 1), (2, 2, 3, 0), (2, 2, 4, 20), (2, 2, 5, 2),
                 (2, 2, 7, 1000)], min_signal_voxels=1)
    assert r['signal_depth_um'][0] == pytest.approx(np.sqrt(11))
    assert r['start_depth_um'][0] == pytest.approx(np.sqrt(11))
    assert r['voxel_count'][0] == 2
    assert r['mean'][0] == 11
    assert r['status_code'][0] == 0


def test_late_start_moves_end_too_instead_of_clamping_to_the_old_fixed_end():
    r = project([(2, 2, 2, 1), (2, 2, 5, 2), (2, 2, 6, 20), (2, 2, 7, 40)],
                min_signal_voxels=1, max_start_depth_um=6)
    assert r['signal_depth_um'][0] == pytest.approx(np.sqrt(27))
    assert r['start_depth_um'][0] > 5
    assert r['end_depth_um'][0] == pytest.approx(np.sqrt(27) + 2)
    assert r['end_depth_um'][0] > r['max_start_depth_um']
    assert r['status_code'][0] == 0
    assert r['voxel_count'][0] == 2 and r['mean'][0] == 30


def test_absent_signal_remains_distinct_from_a_detected_start_beyond_end():
    r = project([(2, 2, 2, 10), (2, 2, 6, 5)], min_signal_voxels=1)
    assert np.isinf(r['signal_depth_um']).all()  # Equality to threshold is not signal.
    assert np.isinf(r['start_depth_um']).all()
    assert (r['status_code'] == 1).all()
    assert np.isnan(r['mean']).all() and not r['voxel_count'].any()


def test_supported_onset_ignores_isolated_bright_voxels():
    samples = [(2, 2, 2, 100), (2, 2, 3, 0), (2, 2, 4, 20),
               (2, 3, 4, 20), (3, 2, 4, 30), (2, 2, 5, 2)]
    r = project(samples, min_signal_voxels=2, bin_width_um=.5, return_profiles=True)
    assert r['signal_depth_um'][0] == pytest.approx(np.sqrt(14))
    assert r['voxel_count'][0] == 3
    assert r['mean'][0] == pytest.approx(52 / 3)
    assert r['depth_bin_count'].sum() == len(samples)
    assert r['depth_bin_signal_count'].sum() == 4


def test_z_dependent_threshold_and_search_start_are_applied_in_physical_depth():
    threshold = np.full(22, 10.)
    threshold[2] = 100.
    r = project([(2, 2, 2, 20), (3, 2, 2, 20), (4, 2, 2, 2)],
                signal_threshold=threshold, min_signal_voxels=1)
    assert r['signal_depth_um'][0] == pytest.approx(np.sqrt(6))
    assert r['mean'][0] == 11
    later = project([(2, 2, 2, 20), (2, 2, 5, 30)], start_depth_um=3., min_signal_voxels=1)
    assert later['start_depth_um'][0] == pytest.approx(np.sqrt(18))
    assert later['mean'][0] == 30


def test_signal_past_start_cap_is_ignored_even_inside_the_collection_range():
    r = project([(2, 2, 2, 1), (2, 2, 6, 20)], max_start_depth_um=5, min_signal_voxels=1)
    assert r['collected_voxel_count'][0] == 2
    assert not r['signal_found'][0]
    assert np.isinf(r['start_depth_um'][0]) and np.isnan(r['mean'][0])


def test_batch_invariance():
    samples = [(z, 2, x, z * 10 + x) for z in range(2, 6) for x in range(2, 6)]
    a = project(samples, batch_voxels=1, min_signal_voxels=2)
    b = project(samples, batch_voxels=10000, min_signal_voxels=2)
    for key in ('mean', 'voxel_count', 'signal_depth_um', 'start_depth_um', 'status_code'):
        np.testing.assert_array_equal(a[key], b[key])


def test_anisotropic_translated_coordinates_and_readonly_inputs():
    spacing = np.array([.8, .5, .3])
    origin = np.array([10., -4., 30.])
    mesh = box(origin + [.31, .27, .39], origin + [10., 10., 10.])
    image, labels = sparse_volume([(2, 2, 2, 20), (3, 2, 2, 2), (5, 2, 2, 1000)])
    before = image.copy()
    r = project_signal_started_voxel_mean(
        mesh, image, spacing_zyx=spacing, origin_xyz=origin, signal_threshold=10,
        start_depth_um=0, max_start_depth_um=4, inward_extent_um=2,
        min_signal_voxels=1, labels_zyx=labels, label_id=31)
    expected_onset = np.linalg.norm(np.array([2, 2, 2]) * spacing[::-1] - [.31, .27, .39])
    assert r['start_depth_um'][0] == pytest.approx(expected_onset)
    assert r['end_depth_um'][0] == pytest.approx(expected_onset + 2)
    assert r['mean'][0] == 11 and r['voxel_count'][0] == 2
    np.testing.assert_array_equal(image, before)


def test_background_threshold_excludes_labeled_tissue_and_interpolates_missing_slices():
    image = np.full((3, 10, 10), 100.)
    image[2] = 300.
    labels = np.zeros_like(image, dtype=np.uint8)
    labels[:, :5, :5] = 1
    image[labels == 1] = 10000.
    labels[1] = 1  # No background in the middle slice.
    r = estimate_slice_background(image, labels, spacing_zyx=(1, 1, 1),
                                   sample_stride=1, clearance_um=0, minimum_samples=10)
    np.testing.assert_allclose(r['threshold'], [100, 200, 300])
    np.testing.assert_array_equal(r['interpolated'], [False, True, False])
    with pytest.raises(ValueError, match='No slice'):
        estimate_slice_background(image, np.ones_like(labels), spacing_zyx=(1, 1, 1))
