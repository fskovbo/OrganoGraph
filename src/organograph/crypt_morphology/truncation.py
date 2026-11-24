"""Explicit mode matching for lower-degree use of exported coefficients."""
import numpy as np


def truncate_coefficients(coefficients, source_basis, target_basis):
    """Select shared modes, accounting for normalization; this does NOT refit.

    Mode ordering is not a prefix across degrees. The combined dictionary is
    nonorthogonal: truncation differs from fitting observations at lower degree.
    Supports XYZ coefficients and arbitrary scalar-channel arrays.
    """
    c = np.asarray(coefficients)
    if c.shape[0] != source_basis.n_modes or abs(source_basis.half_angle-target_basis.half_angle) > 1e-12:
        raise ValueError('Source coefficient/domain mismatch')
    def key(mode):
        return mode[0], mode[1], round(mode[2], 9), mode[3]
    source = {key(mode): (i, mode[4]) for i, mode in enumerate(source_basis.modes)}
    result = []
    for mode in target_basis.modes:
        if key(mode) not in source:
            raise ValueError('Target requests a mode absent from the source basis')
        i, norm = source[key(mode)]
        result.append(c[i]*(norm/mode[4]))
    return np.asarray(result)
