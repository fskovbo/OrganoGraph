"""Plane sections must preserve the supplied frame and actual surface geometry."""

import numpy as np
import pytest

from organograph.mesh.slices import mesh_plane_segments


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_translated_anisotropic_box_sections(axis):
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                         [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                      [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                      [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    size = np.array([2., 3., 5.])
    origin = np.array([-4., 7., 13.])
    vertices = vertices * size + origin
    original = vertices.copy()
    position = origin[axis] + 0.37 * size[axis]
    segments = mesh_plane_segments(vertices, faces, axis=axis, position=position)
    np.testing.assert_allclose(segments[..., axis], position)
    keep = [i for i in range(3) if i != axis]
    np.testing.assert_allclose(segments.min(axis=(0, 1))[keep], origin[keep])
    np.testing.assert_allclose(segments.max(axis=(0, 1))[keep], (origin + size)[keep])
    perimeter = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1).sum()
    assert perimeter == pytest.approx(2 * size[keep].sum())
    np.testing.assert_array_equal(vertices, original)
    outside = mesh_plane_segments(vertices, faces, axis=axis, position=origin[axis] - 1)
    assert outside.shape == (0, 2, 3)
