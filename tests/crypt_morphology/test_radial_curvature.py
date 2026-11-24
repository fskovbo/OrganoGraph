"""Analytic, independent spatial-autodiff and coefficient-gradient checks."""
import math
import unittest
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from organograph.crypt_morphology.basis import CapBasis
from organograph.crypt_morphology.radial_representation import directions_from_cap
from organograph.crypt_morphology.radial_curvature import (
    RadialCurvature, cap_derivative_matrices, cap_quadrature,
    fundamental_curvatures, curvature_mse,
)


def spatial_oracle(q, p, basis, order, scale):
    """Independent Torch Legendre recurrence; autodiff w.r.t. spatial q only."""
    theta, phi = q.unbind()
    x, sine = theta.cos(), theta.sin()
    coefficients = []
    for kind, m, nu, trig, norm in basis.modes:
        if kind == 'rim':
            radial = (theta/2).tan()**m
        else:
            # All interior degrees on a hemisphere are integers.
            value = (-1)**m*math.prod(range(1, 2*m, 2))*sine**m
            if int(nu) == m:
                radial = value
            else:
                previous, value = value, (2*m+1)*x*value
                for ell in range(m+2, int(nu)+1):
                    previous, value = value, ((2*ell-1)*x*value-(ell+m-1)*previous)/(ell-m)
                radial = value
            radial = radial*norm
        coefficients.append(radial*((m*phi).cos() if trig == 'cos' else (m*phi).sin()))
    f = torch.stack(coefficients)@p[:basis.n_modes]
    b = p[basis.n_modes:-1]
    terms = [torch.ones_like(phi)]
    for m in range(1, order+1): terms.extend([(m*phi).cos(), (m*phi).sin()])
    h = torch.stack(terms)@b
    t = (theta/2).tan()
    rho = b[0].exp()*t/(1-t+t*(b[0]-h).exp())
    angle = 2*rho.atan()
    d = torch.stack([angle.sin()*phi.cos(), angle.sin()*phi.sin(), angle.cos()])
    return scale*p[-1].exp()*f.exp()*d


class RadialCurvatureTests(unittest.TestCase):
    def test_tiny_sphere_radius_factorization_and_scaled_backward(self):
        op=RadialCurvature(3,1,1.,n_rings=4,n_sectors=12)
        p=torch.zeros(op.parameter_count,dtype=torch.float64)
        p[0]=-170.;p.requires_grad_()
        fields=op(p)
        expected_h=math.exp(170);expected_k=math.exp(340)
        torch.testing.assert_close(fields['mean'],torch.full_like(fields['mean'],expected_h),rtol=1e-12,atol=0)
        torch.testing.assert_close(fields['gaussian'],torch.full_like(fields['gaussian'],expected_k),rtol=1e-12,atol=0)
        self.assertTrue(fields['valid'].all())
        loss=fields['gaussian'].square().mean()
        (loss/loss.detach()).backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertAlmostEqual(float(p.grad[0]),-4.,places=10)

    def test_basis_values_and_derivatives_match_finite_differences(self):
        basis = CapBasis.build(8)
        q = np.array([[.13, .32], [.71, 2.2], [1.4, 5.1]])
        values = cap_derivative_matrices(basis, q)
        np.testing.assert_allclose(values[0], basis.evaluate(q), atol=1e-13)
        step = 2e-5
        for axis, first, second in [(0, 1, 3), (1, 2, 5)]:
            d = np.zeros_like(q); d[:, axis] = step
            a, b = basis.evaluate(q+d), basis.evaluate(q-d)
            np.testing.assert_allclose(values[first], (a-b)/(2*step), atol=2e-7, rtol=2e-7)
            np.testing.assert_allclose(values[second], (a-2*values[0]+b)/step**2, atol=1e-4, rtol=2e-5)
        dt, dp = np.array([step, 0]), np.array([0, step])
        mixed = (basis.evaluate(q+dt+dp)-basis.evaluate(q+dt-dp)-basis.evaluate(q-dt+dp)+basis.evaluate(q-dt-dp))/(4*step**2)
        np.testing.assert_allclose(values[4], mixed, atol=3e-5, rtol=3e-6)

    def test_sphere_is_exact_with_nonround_opening_and_rim_points(self):
        for q in [None, np.array([[.03, .4], [1.2, .7], [np.pi/2, 2.8]])]:
            op = RadialCurvature(6, 3, 2., n_rings=16, n_sectors=64, theta_phi=q)
            p = torch.zeros(2, op.parameter_count, dtype=torch.float64)
            p[:, -1] = math.log(1.5)
            p[1, op.body_modes:-1] = torch.tensor([.2, .1, -.2, .03, -.04, .02, .01])
            result = op(p)
            torch.testing.assert_close(result['mean'], torch.full_like(result['mean'], 1/3), atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(result['gaussian'], torch.full_like(result['gaussian'], 1/9), atol=1e-11, rtol=1e-11)
            self.assertTrue(result['valid'].all())
            if q is None:
                self.assertAlmostEqual(float(result['area_weights'][0].sum()), 2*np.pi*9, places=10)

    def test_ellipsoid_implicit_curvature_and_rigid_invariance(self):
        q, _ = cap_quadrature(8, 32)
        theta, phi = torch.tensor(q).T
        st, ct, sp, cp = theta.sin(), theta.cos(), phi.sin(), phi.cos()
        axes = torch.tensor([1.3, .8, 1.7], dtype=torch.float64)
        X = torch.stack([st*cp, st*sp, ct], -1)*axes
        xt = torch.stack([ct*cp, ct*sp, -st], -1)*axes
        xp = torch.stack([-st*sp, st*cp, torch.zeros_like(st)], -1)*axes
        xtt = -X
        xtp = torch.stack([-ct*sp, ct*cp, torch.zeros_like(st)], -1)*axes
        xpp = torch.stack([-st*cp, -st*sp, torch.zeros_like(st)], -1)*axes
        H, K, area, normal = fundamental_curvatures(xt, xp, xtt, xtp, xpp)
        A = 1/axes.square(); Ax = X*A; norm = Ax.norm(dim=-1)
        expected_h = .5*(A.sum()/norm-(Ax.square()*A).sum(-1)/norm**3)
        expected_k = A.prod()/norm**4
        torch.testing.assert_close(H, expected_h, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(K, expected_k, atol=1e-12, rtol=1e-12)
        rot = torch.tensor(Rotation.from_rotvec([.3, -.2, .6]).as_matrix())
        moved = fundamental_curvatures(*[v@rot.T for v in [xt, xp, xtt, xtp, xpp]])
        torch.testing.assert_close(moved[0], H); torch.testing.assert_close(moved[1], K)
        torch.testing.assert_close(moved[3], normal@rot.T)

    def test_full_operator_matches_independent_spatial_autodiff(self):
        basis = CapBasis.build(6); order = 3
        q = np.array([[.07, .3], [.5, 1.7], [1.45, 5.3]])
        op = RadialCurvature(6, order, 2.7, theta_phi=q)
        p = torch.tensor(np.random.default_rng(4).normal(0, .06, op.parameter_count))
        result = op(p)
        for i, point in enumerate(torch.tensor(q)):
            fun = lambda coords: spatial_oracle(coords, p, basis, order, 2.7)
            jac = torch.autograd.functional.jacobian(fun, point)
            hess = torch.stack([torch.autograd.functional.hessian(lambda coords: fun(coords)[a], point) for a in range(3)])
            H, K, area, normal = fundamental_curvatures(jac[:, 0], jac[:, 1], hess[:, 0, 0], hess[:, 0, 1], hess[:, 1, 1])
            for name, expected in [('mean', H), ('gaussian', K), ('vertices', fun(point)), ('normals', normal), ('area_jacobian', area)]:
                torch.testing.assert_close(result[name][i], expected, atol=2e-10, rtol=2e-10)

    def test_coefficient_gradcheck_body_opening_and_size(self):
        op = RadialCurvature(3, 2, 1.7, theta_phi=np.array([[.15, .4], [.8, 2.1], [1.4, 5.3]]))
        p = torch.tensor(np.random.default_rng(8).normal(0, .04, (1, op.parameter_count)), requires_grad=True)
        def fields(x):
            result = op(x)
            return result['mean'], result['gaussian'], result['area_weights']
        self.assertTrue(torch.autograd.gradcheck(fields, (p,), eps=1e-6, atol=1e-5, rtol=2e-4))

    def test_physical_scale_and_size_gradient(self):
        op = RadialCurvature(6, 3, 20., n_rings=8, n_sectors=32)
        p = torch.tensor(np.random.default_rng(10).normal(0, .02, (1, op.parameter_count)), requires_grad=True)
        a = op(p); bigger = p.detach().clone(); bigger[:, -1] += np.log(3)
        b = op(bigger)
        for name, factor in [('mean', 1/3), ('gaussian', 1/9), ('area_weights', 9), ('vertices', 3)]:
            torch.testing.assert_close(b[name], a[name]*factor, rtol=1e-12, atol=1e-12)
        dh = torch.autograd.grad(a['mean'].sum(), p, retain_graph=True)[0][0, -1]
        dk = torch.autograd.grad(a['gaussian'].sum(), p)[0][0, -1]
        torch.testing.assert_close(dh, -a['mean'].sum()); torch.testing.assert_close(dk, -2*a['gaussian'].sum())

    def test_loss_has_fixed_targets_and_nonzero_shape_gradients(self):
        op = RadialCurvature(4, 2, n_rings=6, n_sectors=24)
        p = torch.zeros(2, op.parameter_count, dtype=torch.float64, requires_grad=True)
        target = op(p)
        same = curvature_mse(op(p), target)
        self.assertEqual(float(same['mean'].detach().sum()), 0.)
        changed = p.detach().clone(); changed[:, 0] = .1; changed.requires_grad_()
        losses = curvature_mse(op(changed), target)
        (losses['mean']+losses['gaussian']).mean().backward()
        self.assertIsNone(p.grad)
        self.assertTrue(torch.isfinite(changed.grad).all())
        self.assertGreater(float(changed.grad.norm()), .01)

    def test_pole_is_explicitly_excluded_and_warp_can_have_directional_limits(self):
        with self.assertRaisesRegex(ValueError, 'pole'):
            RadialCurvature(theta_phi=np.array([[0., 0.]]))
        spreads = []
        for theta in [1e-3, 5e-4]:
            q = np.column_stack([np.full(128, theta), np.arange(128)*2*np.pi/128])
            op = RadialCurvature(3, 2, theta_phi=q)
            p = torch.zeros(2, op.parameter_count, dtype=torch.float64)
            p[:, 1] = .1  # rim m=1 cos: a nonzero log-radius gradient at the pole
            p[1, op.body_modes+3] = .25  # angular opening m=2 cos
            result = op(p)
            spreads.append(np.ptp(result['mean'].numpy(), axis=1))
        self.assertLess(spreads[-1][0], 1e-3)  # smooth round-opening control
        self.assertGreater(spreads[-1][1], .01)
        self.assertLess(abs(spreads[-1][1]-spreads[0][1]), .002)

    def test_nonfinite_predictions_are_not_silently_repaired(self):
        op = RadialCurvature(3, 1, n_rings=4, n_sectors=12)
        p = torch.zeros(op.parameter_count, dtype=torch.float64); p[0] = float('nan')
        self.assertFalse(op(p)['valid'].any())
        with self.assertRaises(ValueError): op(torch.zeros(3, dtype=torch.float64))


if __name__ == '__main__': unittest.main()
