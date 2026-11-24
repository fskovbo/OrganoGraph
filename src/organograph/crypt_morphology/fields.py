"""Optional named scalar channels on the original parent mesh and cap basis."""
from dataclasses import dataclass, field
import numpy as np
from scipy.linalg import lstsq

from .parameterization import disk_to_cap
from .patches import triangle_areas


@dataclass
class ScalarField:
    values: np.ndarray
    units: str = 'unspecified'
    metadata: dict = field(default_factory=dict)


def fit_scalar_fields(patch, mapping, basis, fields, *, regularization=1e-8):
    """Fit named scalar values on a patch; NaN means missing, never zero.

    Fields may be transferred from a parent mesh by ClippedPatch.transfer first.
    Categorical labels must be converted to separate indicator/probability
    channels before interpolation. Geometry and scalar fits use the same chart.
    """
    names = list(fields)
    if not names:
        return np.empty((len(patch.vertices), 0)), np.empty((basis.n_modes, 0)), []
    bary = np.array([[2/3, 1/6, 1/6], [1/6, 2/3, 1/6], [1/6, 1/6, 2/3]])
    uv = np.einsum('qa,fad->fqd', bary, mapping.uv[patch.faces]).reshape(-1, 2)
    matrix = basis.evaluate(disk_to_cap(uv, basis.half_angle))
    weights = np.repeat(triangle_areas(patch.vertices, patch.faces)/3, 3)
    outputs, values, metadata = [], [], []
    for name, item in fields.items():
        x = np.asarray(item.values, float)
        if x.shape != (len(patch.vertices),) or np.isinf(x).any():
            raise ValueError(f'Invalid scalar field {name!r}')
        targets = np.einsum('qa,fa->fq', bary, x[patch.faces]).ravel()
        valid = np.isfinite(targets)
        c = np.full(basis.n_modes, np.nan)
        info = dict(name=name, units=item.units, metadata=item.metadata,
                    valid_area_fraction=float(weights[valid].sum()/weights.sum()))
        if valid.sum() >= basis.n_modes:
            w = np.sqrt(weights[valid]/weights[valid].sum())
            a, b = matrix[valid]*w[:, None], targets[valid]*w
            rank = int(np.linalg.matrix_rank(a))
            info['data_rank'] = rank
            if rank == basis.n_modes:
                a = np.vstack([a, np.diag(np.sqrt(regularization)*basis.regularization_weights())])
                b = np.r_[b, np.zeros(basis.n_modes)]
                c = lstsq(a, b, lapack_driver='gelsy')[0]
                info['status'] = 'ok'
            else:
                info['status'] = 'insufficient_rank'
        else:
            info['status'] = 'insufficient_observations'
        values.append(x); outputs.append(c); metadata.append(info)
    return np.column_stack(values), np.column_stack(outputs), metadata
