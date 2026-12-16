"""Calibrate an optional translation on one organoid at a time."""
from dataclasses import dataclass
import warnings

import numpy as np

from .nucleus_registration import Registration
from .registration_quality import scan


@dataclass(frozen=True)
class Calibration:
    mode: str
    registration: Registration
    reason: str
    folds: tuple = ()

    def metadata(self):
        return dict(mode=self.mode, transform=self.registration.metadata(),
                    reason=self.reason, folds=self.folds)


def _translation(grid, scores, blocks):
    """Choose on seven octants, check improvement on the remaining octant.

    The same complete windows enter every grid score. Folds never use DAPI,
    assigned patches or the held-out nuclei to choose their displacement.
    """
    zero = np.flatnonzero((grid == 0).all(axis=1)).item()
    best = grid[scores.mean(axis=1).argmax()]
    folds = []
    for block in np.unique(blocks):
        test = blocks == block
        if test.sum() < 10 or (~test).sum() < 40:
            continue
        train = scores[:,~test].mean(axis=1).argmax()
        local = scores[:,test].mean(axis=1).argmax()
        gain = scores[train,test]-scores[zero,test]
        agrees = np.linalg.norm(grid[local]-grid[train]) <= 1.2
        folds.append(dict(block=int(block), size=int(test.sum()), trained=grid[train].tolist(),
                          local=grid[local].tolist(), gain=float(gain.mean()),
                          improved=float((gain>0).mean()), agrees=bool(agrees)))
    if len(folds) < 6:
        reason = 'Too few populated spatial blocks'
    elif np.any(abs(best) >= abs(grid).max(axis=0)):
        reason = 'Optimum at search limit'
    elif np.linalg.norm(best) < .5:
        reason = 'No appreciable displacement'
    elif np.mean([f['agrees'] and f['gain'] >= .03 and f['improved'] > .55
                  for f in folds]) < .75 or min(f['gain'] for f in folds) < -.03:
        reason = 'Inconsistent spatial estimates or insufficient held-out improvement'
    else:
        return Calibration('auto', Registration(best), 'Spatial checks passed', tuple(folds))
    return Calibration('auto', Registration(), reason, tuple(folds))


def calibrate(mode='off', *, offset_xyz_um=None, bcat=None, measured_xyz=None,
              spacing_zyx=None, origin_xyz=None):
    """Return a decision for this image only. Never reuse a previous calibration."""
    if mode == 'manual':
        if offset_xyz_um is None:
            raise ValueError('Manual registration requires an XYZ offset in µm')
        return Calibration(mode, Registration(offset_xyz_um), 'Explicit manual translation')
    if offset_xyz_um is not None or mode not in ('auto', 'off'):
        raise ValueError('Choose off, auto or manual. Only manual takes an offset')
    if mode == 'off':
        return Calibration(mode, Registration(), 'Original measurements requested')
    xyz = Registration().apply(measured_xyz)
    spacing = np.asarray(spacing_zyx, float)
    origin = np.asarray(origin_xyz, float)
    if (spacing.shape != (3,) or origin.shape != (3,) or not np.isfinite(origin).all()
            or not np.isfinite(spacing).all() or (spacing<=0).any() or bcat is None):
        raise ValueError('Supply a Bcat volume, positive ZYX spacing and XYZ origin')
    try:
        decision = _translation(*scan(bcat, None, xyz, Registration(), spacing_zyx=spacing,
                                      origin_xyz=origin, validation=True))
    except ValueError as exc:
        if 'Insufficient nuclei' not in str(exc):
            raise
        decision = Calibration(mode, Registration(), str(exc))
    if not decision.registration.enabled:
        warnings.warn(f'Automatic registration OFF · {decision.reason}', UserWarning, stacklevel=2)
    return decision

