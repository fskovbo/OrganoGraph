import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from organograph.crypt_morphology.basis import CapBasis
from organograph.crypt_morphology.patches import extract_patch, surface_moments
from organograph.crypt_morphology.radial import (
    analyze_radial_patch, angular_chart_triangles, find_radial_origin,
    origin_metrics, radial_overlap_pairs,
)


def radial_bowl():
    q, f = CapBasis.build(2).reference_mesh(10, 32)
    theta, phi = q.T
    r = 1 + .22*np.sin(theta)**2*np.cos(3*phi)
    v = r[:, None]*np.column_stack([np.sin(theta)*np.cos(phi),
                                    np.sin(theta)*np.sin(phi), -np.cos(theta)])
    return extract_patch(v, f)


def hooked_tube():
    theta = np.linspace(0, 1.3*np.pi, 32)
    phi = np.arange(24)*2*np.pi/24
    v = np.array([[(2+.3*np.cos(p))*np.cos(t), (2+.3*np.cos(p))*np.sin(t), .3*np.sin(p)]
                  for t in theta for p in phi])
    v = np.vstack([[2, 0, 0], v])
    f = [(0, 1+(j+1)%24, 1+j) for j in range(24)]
    for ring in range(len(theta)-1):
        for j in range(24):
            a, b = 1+ring*24+j, 1+ring*24+(j+1)%24
            f.extend([(a, b, a+24), (b, b+24, a+24)])
    return extract_patch(v, np.array(f))


class RadialTests(unittest.TestCase):
    def test_positive_radial_nonconvex_bowl(self):
        p = radial_bowl()
        result = origin_metrics(p.vertices, p.faces, p.boundary, np.zeros(3))
        self.assertTrue(result['radial_pass'])
        self.assertGreater(result['min_clearance_relative'], .1)
        self.assertLess(result['rim_cone_rms_degrees'], 1e-8)

    def test_overlapping_ray_cones_at_different_distances(self):
        a = np.array([[-1, -1, 1], [1, -1, 1], [0, 1, 1]], float)
        v = np.vstack([a, 2*a]); f = np.array([[0, 1, 2], [3, 4, 5]])
        np.testing.assert_array_equal(radial_overlap_pairs(v, f, np.zeros(3)), [[0, 1]])
        # Actual triangles are disjoint in 3D; radial chord intersection would miss this.
        for seed in range(4):
            rotation = Rotation.random(random_state=seed).as_matrix()
            np.testing.assert_array_equal(radial_overlap_pairs(v @ rotation.T, f, np.zeros(3)), [[0, 1]])

    def test_shared_projected_edge_is_not_an_overlap(self):
        v = np.array([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
        f = np.array([[0, 1, 2], [0, 2, 3]])
        for seed in range(4):
            rotation = Rotation.random(random_state=seed).as_matrix()
            self.assertEqual(len(radial_overlap_pairs(v @ rotation.T, f, np.zeros(3))), 0)

    def test_clipping_covers_a_chart_without_triangle_vertices_inside(self):
        v = np.array([[-8, -5, 1], [8, -5, 1], [0, 8, 1]], float)
        charts = list(angular_chart_triangles(v, np.array([[0, 1, 2]]), np.zeros(3)))
        tri, _ = charts[4]  # +z chart is entirely contained in this ray cone.
        area = .5*np.abs(np.linalg.det(tri[:, 1:]-tri[:, :1])).sum()
        self.assertAlmostEqual(area, 4., places=10)

    def test_rigid_scale_winding_invariance(self):
        p = radial_bowl()
        first = analyze_radial_patch(p.vertices, p.faces, p.boundary)
        rotation = Rotation.from_rotvec([.7, -.5, 1.2]).as_matrix()
        moved = 5*p.vertices @ rotation.T + [120, -70, 55]
        second = analyze_radial_patch(moved, p.faces[:, ::-1], p.boundary[::-1])
        for a, b in zip(first, second):
            self.assertTrue(a['radial_pass'] and b['radial_pass'])
            self.assertAlmostEqual(a['min_clearance_relative'], b['min_clearance_relative'], places=7)

    def test_non_self_intersecting_hook_has_no_radial_origin(self):
        p = hooked_tube()
        _, center, radius = surface_moments(p.vertices, p.faces)
        _, info = find_radial_origin((p.vertices-center)/radius, p.faces)
        self.assertEqual(info['unrestricted_status'], 'infeasible_at_tolerance')

    def test_spherical_projection_detects_a_small_overlap(self):
        a = np.array([[-1, -1, 2], [1, -1, 2], [0, 1, 2]], float)
        # Shift the second triangle almost one full width; overlap remains small.
        b = 2*(a+[1.999, 0, 0])
        self.assertEqual(len(radial_overlap_pairs(np.vstack([a, b]), np.array([[0, 1, 2], [3, 4, 5]]), np.zeros(3))), 1)

    def test_skinny_cut_triangle_keeps_its_shared_vertex_when_clipped(self):
        # A real cut produced a false overlap with edge-plane inversion. Direct
        # triangle clipping must retain this vertex without an artificial shift.
        v = np.array([[.3477126001122262, 1.0314631628442292, .8537095885345172],
                      [.39769233787992936, 1.020047138162208, .9231048310560804],
                      [.4153184001063636, 1.051314917544672, .8944976430348787],
                      [.41452248778708317, .9727570578330709, 1.0055783517364527],
                      [.4145226868727749, .972759643995793, 1.0055749489948125]])
        self.assertEqual(len(radial_overlap_pairs(v, np.array([[0, 1, 2], [1, 3, 4]]), np.zeros(3))), 0)


if __name__ == '__main__':
    unittest.main()
