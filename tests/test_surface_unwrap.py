import importlib.util
from types import SimpleNamespace
import unittest

import numpy as np

from organograph.mesh.unwrap import unwrap_surface_atlas


@unittest.skipUnless(importlib.util.find_spec('xatlas'), 'optional xatlas dependency is not installed')
class TestSurfaceAtlas(unittest.TestCase):
    def test_every_face_and_vertex_value_survives_seam_duplication(self):
        vertices = np.array([[0., 0., 0.], [3., 0., 0.], [0., 2., 0.], [0., 0., 1.]])
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        original_vertices, original_faces = vertices.copy(), faces.copy()
        atlas = unwrap_surface_atlas(SimpleNamespace(v=vertices, f=faces), resolution=256, padding=4)
        np.testing.assert_array_equal(atlas['vertex_ids'][atlas['faces']], faces)
        signal = np.array([11., 27., 42., 103.])
        np.testing.assert_array_equal(signal[atlas['vertex_ids']][atlas['faces']], signal[faces])
        assert len(atlas['uv']) > len(vertices)  # Actual seams, not a 3D view.
        assert atlas['diagnostics']['flipped_or_collapsed_faces'] == 0
        assert np.isfinite(atlas['uv']).all()
        assert (atlas['area_ratio'] > 0).all()
        np.testing.assert_array_equal(vertices, original_vertices)
        np.testing.assert_array_equal(faces, original_faces)


if __name__ == '__main__':
    unittest.main()
