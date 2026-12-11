from types import SimpleNamespace

import numpy as np
import pytest

from organograph.projection.volume import project_volume_to_surface, reduce_surface_profiles


def box(lo, hi, top_center=False):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                         [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
    vertices = np.asarray(lo) + vertices * (np.asarray(hi) - lo)
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                      [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                      [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    if top_center:
        vertices = np.vstack([vertices, vertices[4:8].mean(axis=0)])
        faces = np.vstack([faces[:2], faces[4:], [[4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8]]])
    return SimpleNamespace(v=vertices, f=faces)


def test_anisotropic_integer_image_linear_field_and_irregular_depths():
    z, y, x = np.indices((40, 50, 60))
    image = (2 * x + 3 * y + 5 * z).astype(np.uint16)
    spacing = np.array([0.8, 0.5, 0.25])
    origin = np.array([10., -4., 30.])
    mesh = box(origin + [4, 6, 8], origin + [10, 16, 20])
    vertices_before, faces_before = mesh.v.copy(), mesh.f.copy()
    depths = np.array([0.5, 0.9, 1.3])
    result = project_volume_to_surface(mesh, image, spacing_zyx=spacing, origin_xyz=origin,
                                       depths_um=depths, step_um=0.25)
    coefficients = np.array([2., 3., 5.])
    base = ((mesh.v - origin) / spacing[::-1]) @ coefficients
    slope = (-result["normals_xyz"] / spacing[::-1]) @ coefficients
    np.testing.assert_allclose(result["mean"], base + depths[:, None] * slope / 2, atol=2e-5)
    np.testing.assert_allclose(result["max"], base + depths[:, None] * np.maximum(slope, 0), atol=2e-5)
    np.testing.assert_allclose(result["coverage"], 1)
    np.testing.assert_array_equal(mesh.v, vertices_before)
    np.testing.assert_array_equal(mesh.f, faces_before)


def test_reversed_winding_produces_same_inward_projection():
    image = np.indices((17, 17, 17))[2].astype(float)
    mesh = box([4, 4, 2], [12, 12, 10])
    kwargs = dict(spacing_zyx=(1, 1, 1), depths_um=(1, 2), step_um=0.5)
    a = project_volume_to_surface(mesh, image, **kwargs)
    b = project_volume_to_surface(SimpleNamespace(v=mesh.v, f=mesh.f[:, ::-1]), image, **kwargs)
    np.testing.assert_allclose(a["normals_xyz"], b["normals_xyz"])
    np.testing.assert_allclose(a["mean"], b["mean"])


def test_initial_mask_gap_and_no_resumption_across_lumen():
    image = np.full((17, 17, 17), 10, dtype=np.uint16)
    image[:4] = 1000  # Bright tissue beyond the intervening unlabeled lumen.
    labels = np.zeros_like(image, dtype=np.uint8)
    labels[6:9] = 1
    labels[:4] = 1
    mesh = box([4, 4, 2], [12, 12, 10], top_center=True)
    result = project_volume_to_surface(mesh, image, spacing_zyx=(1, 1, 1),
                                       depths_um=(1, 3, 7), labels_zyx=labels, label_id=1,
                                       return_profiles=True)
    assert np.isnan(result["max"][0, 8])
    np.testing.assert_allclose(result["max"][1:, 8], 10)
    np.testing.assert_allclose(result["mean"][1:, 8], 10)
    assert 1.5 <= result["first_depth_um"][2, 8] <= 2
    assert result["last_depth_um"][2, 8] < 5
    assert 0 < result["coverage"][2, 8] < 1
    assert np.isnan(result["profiles"][8, result["offsets_um"] >= 5]).all()


def test_stops_at_mesh_exit_and_reports_partial_depth():
    image = np.full((17, 17, 17), 10, dtype=np.uint16)
    image[:2] = 1000
    mesh = box([4, 4, 2], [12, 12, 10], top_center=True)
    result = project_volume_to_surface(mesh, image, spacing_zyx=(1, 1, 1), depths_um=(15,))
    assert result["max"][0, 8] == 10
    assert result["mean"][0, 8] == 10
    assert result["valid_length_um"][0, 8] == pytest.approx(8)
    assert result["coverage"][0, 8] == pytest.approx(8 / 15)


def test_missing_support_is_nan_not_zero():
    image = np.ones((17, 17, 17), dtype=np.uint16)
    mesh = box([4, 4, 2], [12, 12, 10])
    result = project_volume_to_surface(mesh, image, spacing_zyx=(1, 1, 1), depths_um=(1, 2),
                                       labels_zyx=np.zeros_like(image), label_id=25)
    assert np.isnan(result["max"]).all() and np.isnan(result["mean"]).all()
    assert not result["coverage"].any() and not result["sample_count"].any()


def test_outside_image_does_not_extrapolate_boundary_intensity():
    image = np.full((17, 17, 17), 42, dtype=np.uint16)
    mesh = box([30, 30, 30], [40, 40, 40])
    result = project_volume_to_surface(mesh, image, spacing_zyx=(1, 1, 1), depths_um=(1, 2))
    assert np.isnan(result["max"]).all() and not result["coverage"].any()


def test_open_mesh_is_rejected():
    mesh = box([4, 4, 2], [12, 12, 10])
    mesh.f = mesh.f[1:]
    with pytest.raises(ValueError, match="closed"):
        project_volume_to_surface(mesh, np.ones((17, 17, 17)), spacing_zyx=(1, 1, 1))


def test_band_excludes_bright_signal_on_both_sides():
    result = reduce_surface_profiles(np.array([[100., 4., 8., 2., 900.]]), np.arange(5.),
                                      min_depth_um=1, max_depth_um=3)
    assert result["max"][0] == 8
    assert result["mean"][0] == pytest.approx(5.5)
    assert result["coverage"][0] == 1
    assert result["peak_depth_um"][0] == 2


def test_band_interpolates_non_grid_endpoints_for_linear_profile():
    t = np.arange(0., 2.01, 0.25)
    result = reduce_surface_profiles((10 + 3 * t)[None, :], t,
                                      min_depth_um=0.3, max_depth_um=1.7)
    assert result["max"][0] == pytest.approx(15.1)
    assert result["mean"][0] == pytest.approx(13.)
    assert result["valid_length_um"][0] == pytest.approx(1.4)
    assert result["coverage"][0] == pytest.approx(1.)


def test_band_coverage_uses_band_width_and_does_not_extrapolate_gaps():
    profiles = np.array([[np.nan, 4., 8., np.nan, np.nan]])
    result = reduce_surface_profiles(profiles, np.arange(5.), min_depth_um=1, max_depth_um=4)
    assert result["coverage"][0] == pytest.approx(1 / 3)
    assert result["mean"][0] == 6
    result = reduce_surface_profiles(profiles, np.arange(5.), min_depth_um=2.25, max_depth_um=3.5)
    assert np.isnan(result["max"][0]) and np.isnan(result["mean"][0])
    assert result["coverage"][0] == 0


@pytest.mark.parametrize("minimum,maximum", [(2, 1), (1, 1), (-1, 2), (0, 5)])
def test_band_rejects_empty_reversed_and_out_of_range_intervals(minimum, maximum):
    with pytest.raises(ValueError, match="minimum < maximum"):
        reduce_surface_profiles(np.ones((2, 5)), np.arange(5.),
                                min_depth_um=minimum, max_depth_um=maximum)
