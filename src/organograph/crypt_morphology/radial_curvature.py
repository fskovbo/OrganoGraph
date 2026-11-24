"""Differentiable physical curvature of the existing continuous radial fit.

No triangulation, eigensolve or spatial autodiff is required at runtime. Basis
derivatives are cached in float64 and evaluated by a batched matrix product.
PyTorch is optional for the rest of organograph: import this module explicitly.

The existing angular warp is unchanged. Its pole is not generally C2; this
operator evaluates 0 < theta <= pi/2 and never invents a curvature at the pole.
"""
from functools import lru_cache
import numpy as np
from scipy.special import lpmv
import torch
from torch import nn

from .basis import CapBasis


def cap_derivative_matrices(basis, theta_phi):
    """Return B, B_theta, B_phi, B_tt, B_tp, B_pp, shape (6, Q, modes).

    Derivatives are of the analytic basis, including the independent rim
    extensions. They must not be inferred from the regularization weights.
    """
    q = np.asarray(theta_phi, float)
    if q.ndim != 2 or q.shape[1] != 2 or not len(q) or not np.isfinite(q).all():
        raise ValueError('Expected finite, nonempty (Q, 2) cap coordinates')
    theta, phi = q.T
    if np.any(theta <= 0) or np.any(theta > basis.half_angle):
        raise ValueError('Curvature requires 0 < theta <= cap angle; pole is excluded')
    sine, cosine = np.sin(theta), np.cos(theta)
    r = np.tan(theta/2)/np.tan(basis.half_angle/2)
    columns = []
    for kind, m, nu, trig, norm in basis.modes:
        if kind == 'rim':
            value = r**m
            first = m*value/sine
            second = m*value*(m-cosine)/sine**2
        else:
            value = norm*lpmv(m, nu, cosine)
            previous = norm*lpmv(m, nu-1, cosine)
            first = (nu*cosine*value-(nu+m)*previous)/sine
            second = -cosine/sine*first-(nu*(nu+1)-m*m/sine**2)*value
        if trig == 'cos':
            angular, derivative = np.cos(m*phi), -m*np.sin(m*phi)
        else:
            angular, derivative = np.sin(m*phi), m*np.cos(m*phi)
        columns.append(np.stack([value*angular, first*angular, value*derivative,
            second*angular, first*derivative, -m*m*value*angular]))
    return np.stack(columns, axis=-1)


def cap_quadrature(n_rings=24, n_sectors=96):
    """Gauss-Legendre in cos(theta); return q and dtheta*dphi weights.

    Multiplying these weights by |X_theta cross X_phi| gives physical area.
    Neither the pole nor the artificial rim is an integration node.
    """
    if int(n_rings) != n_rings or n_rings < 2 or int(n_sectors) != n_sectors or n_sectors < 3:
        raise ValueError('Invalid quadrature resolution')
    x, w = np.polynomial.legendre.leggauss(int(n_rings))
    theta = np.arccos((x[::-1]+1)/2)
    phi = (np.arange(n_sectors)+.5)*2*np.pi/n_sectors
    q = np.column_stack([np.repeat(theta, n_sectors), np.tile(phi, n_rings)])
    weights = np.repeat(w[::-1]/2/np.sin(theta), n_sectors)*2*np.pi/n_sectors
    return q, weights


def _fourier_derivatives(phi, order):
    values = [np.stack([np.ones(len(phi)), np.zeros(len(phi)), np.zeros(len(phi))])]
    for m in range(1, order+1):
        c, s = np.cos(m*phi), np.sin(m*phi)
        values.extend([np.stack([c, -m*s, -m*m*c]), np.stack([s, m*c, -m*m*s])])
    return np.stack(values, axis=-1)


@lru_cache(maxsize=12)
def _cached_grid(degree, opening_order, rings, sectors):
    q, weights = cap_quadrature(rings, sectors)
    return q, weights, cap_derivative_matrices(CapBasis.build(degree), q), _fourier_derivatives(q[:, 1], opening_order)


def fundamental_curvatures(x_t, x_p, x_tt, x_tp, x_pp):
    """Mean/Gaussian curvature, area Jacobian and normal from surface derivatives.

    H is positive on an outward-oriented sphere, matching curvature_mean.py.
    Cross-product area avoids subtracting nearly equal E*G and F**2.
    Invalid/degenerate inputs propagate nonfinite results, not clipped geometry.
    """
    dot = lambda a, b: (a*b).sum(-1)
    cross = torch.linalg.cross(x_t, x_p, dim=-1)
    area2 = dot(cross, cross)
    area = area2.sqrt()
    normal = cross/area.unsqueeze(-1)
    E, F, G = dot(x_t, x_t), dot(x_t, x_p), dot(x_p, x_p)
    e, f, g = -dot(normal, x_tt), -dot(normal, x_tp), -dot(normal, x_pp)
    mean = (e*G-2*f*F+g*E)/(2*area2)
    gaussian = (e*g-f*f)/area2
    return mean, gaussian, area, normal


class RadialCurvature(nn.Module):
    """Evaluate packed [body coefficients, opening coefficients, log size].

    physical size = global_scale * exp(last parameter). Accepts (..., P) float32
    or float64 tensors; move the module to the same dtype/device as the input.
    Outputs curvature in inverse input-length units and inverse length squared.
    area_weights are physical quadrature weights. `valid` is a per-point QC
    tensor; callers must reject invalid predictions, not mask their loss away.
    """
    def __init__(self, degree=16, opening_order=8, global_scale=1., *,
                 n_rings=24, n_sectors=96, theta_phi=None):
        super().__init__()
        if int(opening_order) != opening_order or opening_order < 0:
            raise ValueError('Opening order must be a nonnegative integer')
        if not np.isfinite(global_scale) or global_scale <= 0:
            raise ValueError('global_scale must be positive')
        self.degree, self.opening_order = int(degree), int(opening_order)
        basis = CapBasis.build(degree)
        self.body_modes, self.opening_modes = basis.n_modes, 2*self.opening_order+1
        self.parameter_count = self.body_modes+self.opening_modes+1
        self.is_quadrature = theta_phi is None
        if self.is_quadrature:
            q, weights, body, opening = _cached_grid(degree, self.opening_order, n_rings, n_sectors)
        else:
            q = np.asarray(theta_phi, float)
            body = cap_derivative_matrices(basis, q)
            opening = _fourier_derivatives(q[:, 1], self.opening_order)
            weights = np.ones(len(q))  # custom points: area Jacobian only, NOT an integral
        self.n_points = len(q)
        self.register_buffer('theta_phi', torch.tensor(q, dtype=torch.float64))
        self.register_buffer('quadrature_weights', torch.tensor(weights, dtype=torch.float64))
        self.register_buffer('body_derivatives', torch.tensor(body.reshape(-1, self.body_modes).T.copy(), dtype=torch.float64))
        self.register_buffer('opening_derivatives', torch.tensor(opening.reshape(-1, self.opening_modes).T.copy(), dtype=torch.float64))
        self.register_buffer('global_scale', torch.tensor(global_scale, dtype=torch.float64))
        self.register_buffer('t', torch.tensor(np.tan(q[:, 0]/2), dtype=torch.float64))
        self.register_buffer('cos_phi', torch.tensor(np.cos(q[:, 1]), dtype=torch.float64))
        self.register_buffer('sin_phi', torch.tensor(np.sin(q[:, 1]), dtype=torch.float64))

    @classmethod
    def from_spec(cls, spec, **kwargs):
        if spec['size_mode'] != 'physical' or spec['representation'] != 'positive_radial_v1':
            raise ValueError('Expected the physical positive_radial_v1 representation')
        result = cls(spec['degree'], spec['opening_order'], spec['global_scale'], **kwargs)
        if result.body_modes != spec['body_modes'] or result.opening_modes != spec['opening_modes']:
            raise ValueError('Inconsistent radial coefficient counts')
        if spec.get('basis_id', CapBasis.build(spec['degree']).identifier) != CapBasis.build(spec['degree']).identifier:
            raise ValueError('Incompatible radial basis')
        return result

    def forward(self, parameters):
        if parameters.ndim < 1 or parameters.shape[-1] != self.parameter_count:
            raise ValueError(f'Expected (..., {self.parameter_count}) packed radial parameters')
        if parameters.dtype != self.body_derivatives.dtype or parameters.device != self.body_derivatives.device:
            raise ValueError('Move the operator to the input dtype/device before evaluation')
        prefix = parameters.shape[:-1]
        p = parameters.reshape(-1, self.parameter_count)
        f, ft, fp, ftt, ftp, fpp = (p[:, :self.body_modes]@self.body_derivatives).reshape(-1, 6, self.n_points).unbind(1)
        b = p[:, self.body_modes:-1]
        h, hp, hpp = (b@self.opening_derivatives).reshape(-1, 3, self.n_points).unbind(1)
        a = b[:, :1].exp()
        E = (b[:, :1]-h).exp()
        Et, Ep, Epp = E-1, -hp*E, (hp.square()-hpp)*E
        t = self.t
        tt = .5*(1+t.square())
        ttt = t*tt
        D = 1+t*Et
        Dp = t*Ep
        Dpp = t*Epp
        rho = a*t/D
        rt = a*tt/D.square()
        rp = -a*t*Dp/D.square()
        rtt = a*(ttt/D.square()-2*tt.square()*Et/D.pow(3))
        rtp = -2*a*tt*Dp/D.pow(3)
        rpp = a*t*(2*Dp.square()/D.pow(3)-Dpp/D.square())
        inv = 1/(1+rho.square())
        angle = 2*rho.atan()
        Tt, Tp = 2*rt*inv, 2*rp*inv
        Ttt = 2*rtt*inv-4*rho*rt.square()*inv.square()
        Ttp = 2*rtp*inv-4*rho*rt*rp*inv.square()
        Tpp = 2*rpp*inv-4*rho*rp.square()*inv.square()
        st, ct = angle.sin(), angle.cos()
        cp, sp = self.cos_phi, self.sin_phi
        zero = torch.zeros_like(st)
        d = torch.stack([st*cp, st*sp, ct], -1)
        dT = torch.stack([ct*cp, ct*sp, -st], -1)
        dP = torch.stack([-st*sp, st*cp, zero], -1)
        dTP = torch.stack([-ct*sp, ct*cp, zero], -1)
        dPP = torch.stack([-st*cp, -st*sp, zero], -1)
        u = lambda x: x.unsqueeze(-1)
        dt = dT*u(Tt)
        dp = dT*u(Tp)+dP
        dtt = -d*u(Tt.square())+dT*u(Ttt)
        dtp = -d*u(Tt*Tp)+dT*u(Ttp)+dTP*u(Tt)
        dpp = -d*u(Tp.square())+dT*u(Tpp)+2*dTP*u(Tp)+dPP
        radius = u(f.exp())
        # All five derivatives share exp(f). Cancel this common factor before
        # forming curvature ratios: a tiny positive radius must not make the
        # metric determinant or its backward denominators underflow. The log-
        # radius derivatives remain here, so this is an exact factorization.
        xt = u(ft)*d+dt
        xp = u(fp)*d+dp
        xtt = u(ftt+ft.square())*d+2*u(ft)*dt+dtt
        xtp = u(ftp+ft*fp)*d+u(ft)*dp+u(fp)*dt+dtp
        xpp = u(fpp+fp.square())*d+2*u(fp)*dp+dpp
        mean, gaussian, area, normal = fundamental_curvatures(xt, xp, xtt, xtp, xpp)
        scale = self.global_scale*p[:, -1:].exp()
        local_scale = scale*f.exp()
        mean, gaussian = mean/local_scale, gaussian/local_scale.square()
        physical_area = area*local_scale.square()
        valid = torch.isfinite(mean)&torch.isfinite(gaussian)&torch.isfinite(physical_area)&(physical_area>0)
        return dict(mean=mean.reshape(*prefix, self.n_points),
            gaussian=gaussian.reshape(*prefix, self.n_points),
            area_weights=(physical_area*self.quadrature_weights).reshape(*prefix, self.n_points),
            area_jacobian=physical_area.reshape(*prefix, self.n_points),
            vertices=(u(scale)*radius*d).reshape(*prefix, self.n_points, 3),
            normals=normal.reshape(*prefix, self.n_points, 3),
            valid=valid.reshape(*prefix, self.n_points))


def curvature_mse(prediction, target, *, mean_scale=1., gaussian_scale=1., weights=None):
    """Per-sample H/K losses with fixed target weights and detached target fields.

    Scales are fixed physical units (e.g. training-set scales), not per-crypt
    normalization. Optional weights can include a target-defined rim taper.
    Nonfinite predictions propagate to the loss; never drop decoder failures.
    """
    if not np.isfinite([mean_scale, gaussian_scale]).all() or min(mean_scale, gaussian_scale) <= 0:
        raise ValueError('Curvature loss scales must be finite and positive')
    weights = target['area_weights'] if weights is None else weights
    w = weights.detach()/weights.detach().sum(-1, keepdim=True)
    return {name: (w*((prediction[name]-target[name].detach())/scale).square()).sum(-1)
            for name, scale in [('mean', mean_scale), ('gaussian', gaussian_scale)]}
