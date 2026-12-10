"""Analytic radial-fit curvature at native projected-cell cap coordinates.

No lineage-dependent fit, smoothing or interpolation is performed. Cell points
are sampled on their baseline radial fit along the original projection ray.
The pole is not generally C2; points near pole/rim are audited and excluded.
"""
import numpy as np
import torch
from .radial_curvature import RadialCurvature


def sample_cell_curvature(rep, theta_phi, *, angular_margin_degrees=5.):
    """Return one row per input point; invalid/excluded curvatures stay NaN.

    H is positive on a convex outward sphere. H_R and K_R2 remove uniform size
    using the radial fit's physical scale R, which is stored in the result.
    A separate physical-depth mask determines membership in the bottom 75%.
    """
    q = np.asarray(theta_phi, float)
    if q.ndim != 2 or q.shape[1] != 2:
        raise ValueError('Expected (N, 2) native cap coordinates')
    if not np.isfinite(angular_margin_degrees) or not 0 < angular_margin_degrees < 45:
        raise ValueError('Use a positive angular margin below 45 degrees')
    margin = np.deg2rad(angular_margin_degrees)
    valid = np.isfinite(q).all(1) & (q[:, 0] >= margin) & (q[:, 0] <= np.pi/2-margin)
    reason = np.full(len(q), 'angular_margin_or_outside_cap', dtype=object)
    reason[~np.isfinite(q).all(1)] = 'nonfinite_coordinates'
    values = {name: np.full(len(q), np.nan) for name in ['H', 'K', 'H_R', 'K_R2']}
    if valid.any():
        op = RadialCurvature(rep.degree, (len(rep.opening_coefficients)-1)//2,
                             global_scale=1., theta_phi=q[valid])
        p = np.r_[rep.coefficients, rep.opening_coefficients, np.log(rep.frame.scale)]
        with torch.no_grad():
            result = op(torch.as_tensor(p, dtype=torch.float64))
        indices = np.flatnonzero(valid)
        finite = result['valid'].numpy()
        reason[indices] = np.where(finite, 'ok', 'nonfinite_curvature')
        valid[indices[~finite]] = False
        h, k = result['mean'].numpy()[finite], result['gaussian'].numpy()[finite]
        indices = indices[finite]
        for name, x in zip(values, [h, k, h*rep.frame.scale, k*rep.frame.scale**2]):
            values[name][indices] = x
    return {**values, 'valid_curvature': valid, 'curvature_status': reason,
            'radial_scale': np.full(len(q), rep.frame.scale)}
