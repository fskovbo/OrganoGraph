from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from organograph.crypt_morphology.basis import CapBasis
from organograph.crypt_morphology.patches import extract_patch
from organograph.crypt_morphology.mesh_quality import mesh_quality_metrics
from organograph.crypt_morphology.radial_representation import (
    RadialFrame, RadialRepresentation, directions_from_cap, cap_from_points,
    reconstruct_radial, fit_radial_representation, phase_shift_radial, make_radial_frame,
    radial_field_distance, save_radial_representation, load_radial_representation,
    predict_at_source_points,
)


def example_representation():
    basis = CapBasis.build(6)
    c = np.zeros(basis.n_modes)
    c[0], c[1], c[4], c[-1] = .1, .04, -.03, .02
    frame = RadialFrame(np.array([3., 4., 5.]), np.eye(3), 2.3)
    return RadialRepresentation(c, np.array([.05, .11, -.06, .02, .04]), 6, frame)


class RadialRepresentationTests(unittest.TestCase):
    def test_angular_warp_roundtrip_and_positive_monotonicity(self):
        rep = example_representation()
        q, _ = rep.basis.reference_mesh(30, 100)
        directions = directions_from_cap(q, rep.opening_coefficients)
        p = rep.frame.origin+rep.frame.scale*directions
        back, radii = cap_from_points(p, rep.frame, rep.opening_coefficients)
        np.testing.assert_allclose(back[:, 0], q[:, 0], atol=2e-14)
        np.testing.assert_allclose(np.exp(1j*back[1:, 1]), np.exp(1j*q[1:, 1]), atol=2e-14)
        np.testing.assert_allclose(radii, 1, atol=2e-14)
        rng = np.random.default_rng(120)
        for _ in range(6):
            b = rng.normal(0, .35, 9)
            d = directions_from_cap(q, b)
            theta = np.arccos(np.clip(d[1:, 2], -1, 1)).reshape(30, 100)
            self.assertTrue((np.diff(theta, axis=0) > 0).all())

    def test_reconstruction_converges_on_independent_source_vertices(self):
        truth = example_representation()
        v, f = reconstruct_radial(truth, n_rings=40, n_sectors=128)
        patch = extract_patch(v, f)
        errors = []
        for degree in [2, 6]:
            fitted = fit_radial_representation(patch, degree=degree, opening_order=2,
                                               frame=truth.frame, check_source=False)
            predicted, _ = predict_at_source_points(fitted, v)
            errors.append(np.sqrt(np.mean(np.sum((predicted-v)**2, axis=1)))/truth.frame.scale)
        self.assertLess(errors[1], .002)
        self.assertLess(errors[1], errors[0]/5)

    def test_phase_preserves_source_shape_and_field_distance(self):
        rep = example_representation()
        shifted = phase_shift_radial(rep, .37)
        q, _ = rep.basis.reference_mesh(16, 80)
        expected = reconstruct_radial(rep, q+[0, .37])
        np.testing.assert_allclose(reconstruct_radial(shifted, q), expected, atol=2e-13)
        distance = radial_field_distance(rep, shifted)
        self.assertLess(distance['log_radius_rms'], 1e-7)
        self.assertLess(distance['opening_log_stereo_rms'], 1e-6)

    def test_arbitrary_positive_coefficients_do_not_fold(self):
        rep = example_representation()
        rng = np.random.default_rng(17)
        for _ in range(3):
            changed = replace(rep, coefficients=rep.coefficients+rng.normal(0, .03, len(rep.coefficients)),
                              opening_coefficients=rng.normal(0, .2, 5))
            v, f = reconstruct_radial(changed, n_rings=24, n_sectors=96)
            self.assertFalse(mesh_quality_metrics(v, f)['geometry_warning'])

    def test_serialization_and_physical_size(self):
        rep = example_representation()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'radial.npz'
            save_radial_representation(path, rep)
            loaded = load_radial_representation(path)
            np.testing.assert_allclose(reconstruct_radial(rep)[0], reconstruct_radial(loaded)[0])
        unit, _ = reconstruct_radial(rep, coordinates='unit_rms')
        physical, _ = reconstruct_radial(rep, coordinates='physical')
        np.testing.assert_allclose(physical, unit*rep.frame.scale)

    def test_known_frame_respects_rigid_transform(self):
        rep = example_representation()
        v, f = reconstruct_radial(rep, n_rings=24, n_sectors=80)
        fit = fit_radial_representation(extract_patch(v, f), degree=6, opening_order=2, frame=rep.frame)
        rotation = Rotation.from_rotvec([.3, -.8, .6]).as_matrix()
        translation = np.array([100., -20., 40.])
        moved_frame = replace(rep.frame, origin=rep.frame.origin @ rotation.T+translation,
                              axes=rotation @ rep.frame.axes)
        moved = fit_radial_representation(extract_patch(v @ rotation.T+translation, f),
            degree=6, opening_order=2, frame=moved_frame)
        np.testing.assert_allclose(moved.coefficients, fit.coefficients, atol=1e-11)
        np.testing.assert_allclose(moved.opening_coefficients, fit.opening_coefficients, atol=1e-11)

    def test_boundary_error_is_not_hidden_in_radial_residual(self):
        rep = example_representation()
        v, f = reconstruct_radial(rep, n_rings=24, n_sectors=80)
        fit = fit_radial_representation(extract_patch(v, f), degree=6, opening_order=0, frame=rep.frame)
        self.assertGreater(fit.diagnostics['opening_angle_rms_degrees'], 1.)
        self.assertGreater(fit.diagnostics['observations_outside_fitted_opening_fraction'], 0.)

    def test_independent_pose_is_rigid_and_scale_equivariant(self):
        rep = example_representation()
        v, f = reconstruct_radial(rep, n_rings=24, n_sectors=80)
        a = make_radial_frame(extract_patch(v, f))
        rotation = Rotation.from_rotvec([.2, -.5, .7]).as_matrix()
        translation = np.array([40., -10., 70.])
        b = make_radial_frame(extract_patch(3*v @ rotation.T+translation, f))
        np.testing.assert_allclose(b.origin, 3*a.origin @ rotation.T+translation, atol=1e-10)
        np.testing.assert_allclose(b.axes, rotation @ a.axes, atol=1e-10)
        self.assertAlmostEqual(b.scale, 3*a.scale)

    def test_size_change_remains_separate_from_shape_field(self):
        rep = example_representation()
        enlarged = replace(rep, frame=replace(rep.frame, scale=rep.frame.scale*2))
        result = radial_field_distance(rep, enlarged)
        self.assertLess(result['log_radius_rms'], 1e-7)
        self.assertAlmostEqual(result['physical_log_radius_rms'], np.log(2), places=7)


if __name__ == '__main__':
    unittest.main()
