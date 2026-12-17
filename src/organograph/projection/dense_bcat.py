"""Sample a tracked fluorescence field on nested subdivisions of a fixed mesh.

Each interval contributes three positions in XYZ and its fraction of the
integral. Interpolate positions at a common cumulative weight before reading
the TIFF. No spatial interpolation of intensity between vertices is needed.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates


@dataclass
class Paths:
    points: np.ndarray  # vertex, interval, three quadrature sites, xyz
    mass: np.ndarray
    measured: np.ndarray

    def __post_init__(self):
        if (self.points.shape != (*self.mass.shape, 3, 3)
                or self.measured.shape != self.mass.shape[:1]
                or not np.isfinite(self.mass).all() or (self.mass < 0).any()):
            raise ValueError("Invalid path samples or quadrature weights")
        total = self.mass.sum(axis=1)
        if np.any(self.measured & (total <= 0)):
            raise ValueError("Empty integration band at measured vertex")
        self.cuts = np.cumsum(self.mass, axis=1, dtype=float)
        self.cuts /= np.maximum(self.cuts[:, -1:], 1.e-12)

    @classmethod
    def basal(cls, xyz, normals, signal, paths):
        delta = paths['tangent_offset_xyz_um']
        layer = np.arange(delta.shape[1])
        used = layer < np.rint(signal['used_um'][:, None]*2)
        shift = np.where((used & signal['tracked'][:, None])[..., None], delta, 0.)
        depth = signal['start'][:, None]+.25+.5*layer
        center = xyz[:, None]-depth[..., None]*normals[:, None]+shift
        points = center[:, :, None]+normals[:, None, None]*np.array([.25, 0, -.25])[:, None]
        quality = np.cumprod(.7+.3*np.nan_to_num(paths['quality']), axis=1)
        mass = np.where(used, np.where(signal['partial'][:, None], quality, 1.), 0.)
        return cls(points, mass, np.isfinite(signal['mean']))

    @classmethod
    def apical(cls, adjusted, signal):
        # The selected starts can fall between half-micron path nodes.
        start, width = signal['start_joint'], signal['width_joint']
        measured = np.isfinite(signal['mean_joint'])
        if not np.isfinite(start[measured]+width[measured]).all():
            raise ValueError("Missing selected apical band")
        count = np.rint(2*np.nan_to_num(width)).astype(int)
        indices = np.rint(4*np.nan_to_num(start)).astype(int)
        if np.any(indices < 0) or np.any(indices+2*count > 2*(adjusted.shape[1]-1)):
            raise ValueError("Apical band extends beyond track")
        raw = np.empty((len(start), 2*adjusted.shape[1]-1, 3), dtype=adjusted.dtype)
        raw[:, ::2] = adjusted
        raw[:, 1::2] = .5*(adjusted[:, 1:]+adjusted[:, :-1])
        layer = np.arange(count.max())
        idx = indices[:, None, None]+2*layer[:, None]+np.arange(3)
        points = raw[np.arange(len(start))[:, None, None], idx.clip(max=raw.shape[1]-1)]
        return cls(points, (layer < count[:, None]).astype(float), measured)

    def sample(self, volume, ids, weights, batch=6144):
        """Return full and two contiguous half integrals, each normalized as a mean."""
        ids, weights = np.asarray(ids), np.asarray(weights)
        if (ids.ndim != 2 or ids.shape != weights.shape or np.any(weights < 0)
                or not np.allclose(weights.sum(1), 1.) or (ids < 0).any() or (ids >= len(self.points)).any()):
            raise ValueError("Expected triangle indices and convex weights")
        out = np.full((len(ids), 3), np.nan, np.float32)
        good = ((weights == 0) | self.measured[ids]).all(1)
        valid = np.flatnonzero(good)
        for offset in range(0, len(valid), batch):
            use = valid[offset:offset+batch]
            ix, w = ids[use], weights[use]
            # Ignore opposite vertices on a shared edge, including missing paths.
            ix = np.where(w > 0, ix, ix[np.arange(len(ix)), w.argmax(1)][:, None])
            bins = np.sort(self.cuts[ix].reshape(len(ix), -1), axis=1)
            widths = np.diff(bins, axis=1, prepend=0.)
            row, col = np.where(widths > 1.e-10)
            right, width = bins[row, col], widths[row, col]
            q = right-.5*width
            x = np.zeros((len(row), 3, 3))
            for j in range(ix.shape[1]):
                vertex = ix[row, j]
                k = (self.cuts[vertex] < q[:, None]).sum(1)
                x += self.points[vertex, k]*w[row, j, None, None]
            coords = ((x-volume['origin_xyz'])/volume['spacing_zyx'][::-1])[..., ::-1].transpose(2, 0, 1)
            raw = map_coordinates(volume['image'], coords, order=1, output=np.float32, cval=np.nan)
            ok = map_coordinates(volume['labels'], coords, order=0, cval=0) == volume['label_id']
            raw[~ok] = np.nan
            values = .25*(raw[:, 0]+2*raw[:, 1]+raw[:, 2])
            first = np.clip(.5-right+width, 0., width)
            for index, mass in enumerate((width, 2*first, 2*(width-first))):
                out[use, index] = np.bincount(row, values*mass, minlength=len(use))
        return out


def _children(t):
    a, b, c = t.transpose(1, 0, 2)
    u, v, w = (a+b)*.5, (b+c)*.5, (a+c)*.5
    return np.stack([[a,u,w], [u,b,v], [w,v,c], [u,v,w]], axis=0).transpose(2,0,1,3).reshape(-1,3,3)


def subdivide(faces, count, level, original_faces):
    """Split each triangle four ways, with one index per shared midpoint.

    Faces remain in parent order. New sample weights always refer to the
    original paths, even after repeated subdivision.
    """
    template = np.eye(3)[None]
    for _ in range(level):
        template = _children(template)
    edges = faces[:, [[0,1],[1,2],[2,0]]].astype(np.int64)
    key = edges.min(2)*count+edges.max(2)
    _, first, inverse = np.unique(key.ravel(), return_index=True, return_inverse=True)
    u, v, w = (count+inverse.reshape(-1,3).astype(np.int32)).T
    a, b, c = faces.T
    result = np.stack([[a,u,w],[u,b,v],[w,v,c],[u,v,w]], axis=0).transpose(2,0,1).reshape(-1,3)
    face, edge = divmod(first, 3)
    parent, local = divmod(face, len(template))
    weights = .5*(template[local,edge]+template[local,(edge+1)%3])
    return result, original_faces[parent], weights, edges.reshape(-1,2)[first].astype(np.int32)


def interpolate(values, ids, weights):
    """Use only the active triangle vertices for a linear interpolation."""
    return np.sum(np.where(weights > 0, values[ids], 0.)*weights, axis=1)


def descend(index, weights):
    """Locate test points in the four child faces, retaining exact barycentrics."""
    child = np.argmax(weights, axis=1)
    row = np.arange(len(weights))
    middle = weights[row, child] < .5
    local = 2*weights
    local[row, child] -= 1
    local[middle] = 1.-2*weights[middle][:, [2,0,1]]
    child[middle] = 3
    return index*4+child, local

