"""Sample a midpoint-subdivided signal in the original shared polygon charts."""
import numpy as np
from dataclasses import dataclass


@dataclass
class PerturbedEvidence:
    """Apply a sensitivity-test depth perturbation at the same physical sample."""
    field: object
    change: np.ndarray
    clip: bool

    def sample_chart(self, chart, xy):
        x = chart.sample(xy,self.field)+chart.sample(xy,self.change)
        return x.clip(0,1) if self.clip else x


def _sample(ids, weights, reversed_order, faces, values, levels):
    result = np.full(len(ids), np.nan)
    for i, face in enumerate(ids):
        if face < 0:
            continue
        a, b, c = weights[i]
        if reversed_order[i]:
            b, c = c, b
        for _ in range(levels):
            face *= 4
            if a >= .5:
                a, b, c = 2*a-1, 2*b, 2*c
            elif b >= .5:
                face += 1
                a, b, c = 2*a, 2*b-1, 2*c
            elif c >= .5:
                face += 2
                a, b, c = 2*a, 2*b, 2*c-1
            else:
                face += 3
                a, b, c = 1-2*c, 1-2*a, 1-2*b
        u, v, w = faces[face]
        result[i] = ((a*values[u] if a>1e-12 else 0.) +
                     (b*values[v] if b>1e-12 else 0.) +
                     (c*values[w] if c>1e-12 else 0.))
    return result


try:
    from numba import njit
except ImportError:
    pass
else:
    _sample = njit(cache=True)(_sample)


class RefinedEvidence:
    """The triangle order must come from dense_bcat.subdivide at each level."""
    @classmethod
    def load(cls, base, path, *, clip=True):
        with np.load(path) as z:
            return cls(base,z['faces'],np.clip(z['values'],0,1 if clip else 2))

    def __init__(self, base, faces, values, levels=2):
        self.faces = np.asarray(faces)
        self.values = np.asarray(values)
        self.levels = levels
        if levels < 1 or self.faces.shape != (len(base)*4**levels,3):
            raise ValueError('Inconsistent subdivision level')
        if self.values.ndim != 1 or self.faces.min()<0 or self.faces.max()>=len(values):
            raise ValueError('Invalid signal or vertex indices')
        # Original vertices occupy the same corners in successive children.
        for j in range(3):
            if not np.array_equal(self.faces[j*((4**levels-1)//3)::4**levels,j],base[:,j]):
                raise ValueError('Subdivided faces do not match base chart order')

    def sample_chart(self, chart, xy):
        face, weights = chart.barycentric(xy)
        ids = chart.faces[face]
        reverse = chart.vertex_ids[chart.triangles[face,1]] != chart.geometry.surface.f[ids,1]
        return _sample(np.where(face<0,-1,ids), weights, reverse, self.faces, self.values, self.levels)

