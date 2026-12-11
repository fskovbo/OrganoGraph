from types import SimpleNamespace

import numpy as np
import pytest

from organograph.projection.voxel import project_voxels_to_vertices
from test_volume_projection import box


def test_voxel_projection_matches_independent_anisotropic_box_reference():
    spacing = np.array([.8, .5, .3])
    origin = np.array([10., -4., 30.])
    mesh = box(origin + [1.13, 1.27, 1.39], origin + [5.81, 6.17, 6.31])
    z, y, x = np.indices((10, 15, 23))
    image = (100 + 11 * z + 5 * y + x).astype(float)
    labels = np.where(x < 16, 31, 25)
    image[4, 6, 8] = np.nan
    before_v, before_f, before_image = mesh.v.copy(), mesh.f.copy(), image.copy()
    result = project_voxels_to_vertices(mesh, image, spacing_zyx=spacing, origin_xyz=origin,
                                       min_depth_um=.9, max_depth_um=2.1, labels_zyx=labels,
                                       label_id=31, batch_voxels=41)
    points = origin + np.column_stack([x.ravel(), y.ravel(), z.ravel()]) * spacing[::-1]
    distance = np.linalg.norm(points[:, None] - mesh.v[None, :], axis=2)
    owner = distance.argmin(axis=1)
    nearest = distance.min(axis=1)
    valid = ((points > mesh.v.min(axis=0)).all(axis=1) & (points < mesh.v.max(axis=0)).all(axis=1)
             & (nearest >= .9) & (nearest <= 2.1) & (labels.ravel() == 31) & np.isfinite(image.ravel()))
    assert result['assigned_voxels'] == valid.sum()
    for vertex in range(len(mesh.v)):
        values = image.ravel()[valid & (owner == vertex)]
        assert result['voxel_count'][vertex] == len(values)
        if len(values):
            assert result['max'][vertex] == values.max()
            assert result['mean'][vertex] == pytest.approx(values.mean())
        else:
            assert np.isnan(result['max'][vertex]) and np.isnan(result['mean'][vertex])
    observed = result['voxel_count'] > 0
    assert np.all(result['mean_surface_distance_um'][observed] <= result['mean_vertex_distance_um'][observed])
    np.testing.assert_allclose(result['assigned_volume_um3'], result['voxel_count'] * spacing.prod())
    np.testing.assert_array_equal(mesh.v, before_v)
    np.testing.assert_array_equal(mesh.f, before_f)
    np.testing.assert_array_equal(image, before_image)


def test_voxel_projection_rejects_exterior_even_when_label_matches():
    # A tetrahedron has exterior points INSIDE its bounding box.
    v = np.array([[1., 1., 1.], [6., 1., 1.], [1., 6., 1.], [1., 1., 6.]])
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    image = np.zeros((8, 8, 8))
    labels = np.zeros_like(image, dtype=int)
    image[2, 2, 2], labels[2, 2, 2] = 17., 31  # Interior.
    image[5, 5, 5], labels[5, 5, 5] = 99999., 31  # Exterior.
    result = project_voxels_to_vertices(SimpleNamespace(v=v, f=f), image, spacing_zyx=(1, 1, 1),
                                       min_depth_um=0., max_depth_um=10., labels_zyx=labels, label_id=31)
    assert result['assigned_voxels'] == 1
    assert np.nanmax(result['max']) == 17


def test_voxel_projection_does_not_depend_on_winding_or_batch_size():
    mesh = box([1.13, 1.27, 1.39], [6.11, 6.31, 6.41])
    image = np.arange(8**3).reshape((8, 8, 8)).astype(np.uint16)
    kwargs = dict(spacing_zyx=(1, 1, 1), min_depth_um=.8, max_depth_um=3.)
    a = project_voxels_to_vertices(mesh, image, batch_voxels=7, **kwargs)
    b = project_voxels_to_vertices(SimpleNamespace(v=mesh.v, f=mesh.f[:, ::-1]), image,
                                   batch_voxels=10000, **kwargs)
    for key in ('max', 'mean', 'voxel_count', 'mean_vertex_distance_um', 'mean_surface_distance_um'):
        np.testing.assert_allclose(a[key], b[key])


def test_voxel_projection_outside_image_has_no_assignments():
    mesh = box([-10, -10, -10], [-5, -5, -5])
    result = project_voxels_to_vertices(mesh, np.ones((8, 8, 8)), spacing_zyx=(1, 1, 1))
    assert result['assigned_voxels'] == result['candidate_voxels'] == 0
    assert np.isnan(result['max']).all() and np.isnan(result['mean']).all()


@pytest.mark.parametrize('lo,hi', [(-1., 3.), (3., 3.), (5., 3.)])
def test_voxel_projection_rejects_invalid_bands(lo, hi):
    with pytest.raises(ValueError, match='min_depth_um'):
        project_voxels_to_vertices(box([1, 1, 1], [6, 6, 6]), np.ones((8, 8, 8)),
                                   spacing_zyx=(1, 1, 1), min_depth_um=lo, max_depth_um=hi)
