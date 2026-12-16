"""Explicit translation of measured nuclei into the image frame, in XYZ microns."""
from dataclasses import dataclass
import warnings

import numpy as np


@dataclass(frozen=True)
class Registration:
    """A missing translation disables correction. Never infer one from a sample ID."""
    offset_xyz_um: tuple[float, float, float] | None = None

    def __post_init__(self):
        if self.offset_xyz_um is not None:
            v = np.asarray(self.offset_xyz_um, dtype=float)
            if v.shape != (3,) or not np.isfinite(v).all():
                raise ValueError('Specify three finite XYZ translation components in µm')
            object.__setattr__(self, 'offset_xyz_um', tuple(v.tolist()))

    @property
    def enabled(self):
        return self.offset_xyz_um is not None

    @property
    def label(self):
        if not self.enabled:
            return 'Nucleus registration OFF · original coordinates'
        values = ', '.join(f'{x:+g}' for x in self.offset_xyz_um)
        return f'Nucleus registration ON · add ({values}) µm to measured XYZ'

    def apply(self, measured_xyz):
        """Apply once to the source table. Neither images nor meshes are transformed."""
        xyz = np.array(measured_xyz, dtype=float, copy=True)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError('Expected finite nucleus positions with shape (n, 3)')
        if self.enabled:
            warnings.warn(self.label, UserWarning, stacklevel=2)
            xyz += self.offset_xyz_um
        return xyz

    def metadata(self):
        return dict(enabled=self.enabled, offset_xyz_um=self.offset_xyz_um,
                    transform='image_xyz_um = measured_xyz_um + offset_xyz_um' if self.enabled
                    else 'image_xyz_um = measured_xyz_um', label=self.label)

