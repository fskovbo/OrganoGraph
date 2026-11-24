import unittest
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation

from organograph.crypt_morphology.basis import CapBasis
from organograph.crypt_morphology.patches import extract_patch
from organograph.crypt_morphology.origins import OriginPolicy, OriginWorkspace, make_policy_frame
from organograph.crypt_morphology.radial_representation import (
    make_radial_frame, fit_radial_representation, phase_shift_radial,
)
from organograph.crypt_morphology.radial_alignment import field_features, field_distance


def bowl():
    q, faces = CapBasis.build(4).reference_mesh(16, 64)
    theta, phi = q.T
    radius = 1+.15*np.sin(theta)**2*np.cos(3*phi)
    vertices = radius[:, None]*np.column_stack([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])
    return extract_patch(vertices, faces)


class OriginTests(unittest.TestCase):
    def test_reference_is_previous_origin(self):
        patch = bowl()
        previous = make_radial_frame(patch)
        current = make_policy_frame(patch, OriginPolicy())
        np.testing.assert_allclose(current.origin, previous.origin, atol=1e-13)
        np.testing.assert_allclose(current.axes, previous.axes, atol=1e-13)

    def test_policies_are_rigid_and_scale_equivariant(self):
        patch = bowl()
        rotation = Rotation.from_rotvec([.2, -.7, .5]).as_matrix()
        translation = np.array([30., -12., 40.])
        transformed = extract_patch(2.4*patch.vertices @ rotation.T+translation, patch.faces)
        for policy in [OriginPolicy('body', .5), OriginPolicy('maximum', kind='maximum_clearance')]:
            a = make_policy_frame(patch, policy)
            b = make_policy_frame(transformed, policy)
            np.testing.assert_allclose(b.origin, 2.4*a.origin @ rotation.T+translation, atol=2e-7)
            np.testing.assert_allclose(b.axes, rotation @ a.axes, atol=1e-10)
            self.assertAlmostEqual(b.scale, 2.4*a.scale)

    def test_surface_subdivision_does_not_change_origin(self):
        patch = bowl()
        # Subdivide selected faces in place; same piecewise-planar surface/rim.
        count = 100
        faces = patch.faces[:count]
        centers = patch.vertices[faces].mean(axis=1)
        ids = len(patch.vertices)+np.arange(count)
        extra = np.concatenate([np.column_stack([faces[:, i], faces[:, (i+1)%3], ids]) for i in range(3)])
        refined = extract_patch(np.vstack([patch.vertices, centers]), np.vstack([patch.faces[count:], extra]))
        for policy in [OriginPolicy('body', .5), OriginPolicy('maximum', kind='maximum_clearance')]:
            a, b = make_policy_frame(patch, policy), make_policy_frame(refined, policy)
            np.testing.assert_allclose(a.origin, b.origin, atol=2e-7)
            self.assertAlmostEqual(a.scale, b.scale)

    def test_concave_surface_requires_equivariant_constrained_projection(self):
        q, faces = CapBasis.build(3).reference_mesh(24, 96)
        theta, phi = q.T
        r = np.exp(.7*np.sin(4*theta))
        v = r[:, None]*np.column_stack([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])
        patch = extract_patch(v, faces)
        rotation = Rotation.from_rotvec([.2, -.7, .5]).as_matrix()
        offset = np.array([20., -12., 3.])
        policy = OriginPolicy('body', 1.)
        a = make_policy_frame(patch, policy)
        b = make_policy_frame(extract_patch(3*v @ rotation.T+offset, faces), policy)
        self.assertGreater(a.diagnostics['anchor_projection_relative'], .5)
        self.assertGreaterEqual(a.diagnostics['min_clearance_relative'], .02-1e-8)
        np.testing.assert_allclose(b.origin, 3*a.origin @ rotation.T+offset, atol=2e-7)

    def test_joint_phase_and_scale_distance(self):
        patch = bowl()
        rep = fit_radial_representation(patch, degree=6, opening_order=4)
        shifted = phase_shift_radial(rep, .37)
        a, b = field_features(rep), field_features(shifted)
        distance = field_distance(a, b)
        self.assertLess(distance['joint_log_field_rms'], 1e-6)
        scaled = replace(shifted, frame=replace(shifted.frame, scale=2*shifted.frame.scale))
        changed = field_distance(a, field_features(scaled))
        self.assertLess(changed['joint_log_field_rms'], 1e-6)
        self.assertAlmostEqual(changed['physical_body_log_field_rms'], np.log(2), places=6)

    def test_body_anchor_is_identical_rule_on_standalone_mesh(self):
        patch = bowl()
        policy = OriginPolicy('body', .25)
        a = make_policy_frame(patch, OriginPolicy(**policy.to_dict()))
        b = OriginWorkspace(patch).frame(policy)
        np.testing.assert_array_equal(a.origin, b.origin)
        with self.assertRaises(ValueError):
            OriginPolicy(body_fraction=1.1)



if __name__ == '__main__':
    unittest.main()
