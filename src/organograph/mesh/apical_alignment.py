"""Small, smooth normal corrections of a repaired lumen mesh from raw Bcat."""
from types import SimpleNamespace

import igl
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from ..projection.volume import _outward_mesh
from .curvature_mean import vertex_normals


def sheet_peaks(points, normals, volume):
    """Locate a broad sheet in unmasked profiles. Reject ambiguous and one-sided peaks."""
    depths = np.arange(-2., 4.01, .25)
    xyz = points[:, None] + depths[None, :, None]*normals[:, None]
    coords = ((xyz-volume['origin_xyz'])/volume['spacing_zyx'][::-1])[..., ::-1]
    raw = ndi.map_coordinates(volume['image'], coords.transpose(2, 0, 1), order=1,
                              output=np.float32, cval=np.nan)
    finite = np.isfinite(raw).all(axis=1)
    y = ndi.gaussian_filter1d(np.log1p(np.nan_to_num(raw)), 1.15, axis=1)
    i = np.arange(len(points))
    j = y[:, 1:-1].argmax(axis=1)+1
    height = y[i, j]
    left, right = y[i, j-1], y[i, j+1]
    sub = .5*(right-left)/(2*height-left-right).clip(1.e-6)
    peak = depths[j]+.25*sub.clip(-.5, .5)
    rise = height-y[:, :4].mean(axis=1)
    fall = height-y[:, -4:].mean(axis=1)
    # A bright isolated speck or a second comparable maximum is unsafe.
    far = np.max(np.where(abs(depths-peak[:, None]) >= 1.25, y, -np.inf), axis=1)
    width = np.minimum(y[i, j-1], y[i, j+1])-height
    quality = np.clip((rise-.12)/.28, 0., 1.)*np.clip((fall-.06)/.20, 0., 1.)
    quality *= np.clip((height-far)/.12, 0., 1.)
    quality *= finite & (peak >= -.25) & (peak <= 2.5) & (width > -.28)
    return peak, quality


def _displacement(v, f, peak, quality, provenance, limit):
    """Robust agreement followed by gradient and Laplacian regularization."""
    adj = igl.adjacency_matrix(f).tocsr().astype(float)
    degree = np.asarray(adj.sum(axis=1)).ravel()
    avg = diags(1./degree) @ adj
    locked = provenance == 3
    known = (quality > .4) & (provenance == 1)
    if known.sum() < max(4, .01*len(v)):
        return np.zeros(len(v)), np.zeros(len(v)), np.nan
    # Match the empirical offset between the label and the fluorescent
    # sheet. This does not assume that the brightest voxel is the surface.
    target = np.median(peak[known])
    shift = np.clip(peak-target, -1.2, 1.2)
    trust = quality*np.where(provenance == 1, 1., .48)
    trust[locked] = 0.
    mass = avg @ trust
    local = (avg @ (trust*shift))/mass.clip(.001)
    trust *= np.clip((mass-.08)/.25, 0., 1.)*np.exp(-((shift-local)/.6)**2)
    # Keep unsupported sites, the inferred tube and its shared boundary fixed.
    active = ~locked & ((avg @ locked.astype(float)) == 0) & ((avg @ trust) > .015)
    delta = np.zeros(len(v))
    lap = eye(len(v))-avg
    system = diags(trust+.19) + .75*(diags(degree)-adj)/degree.mean() + 1.7*(lap.T@lap)
    if active.any():
        delta[active] = spsolve(system[active][:, active], (trust*shift)[active])
    return np.clip(delta, -limit, limit), trust, target


def _collisions(triangles):
    """Separating-axis check for nonincident triangle pairs, including coplanar pairs."""
    center = triangles.mean(axis=1)
    r = np.linalg.norm(triangles-center[:, None], axis=2).max()
    a, b = cKDTree(center).query_pairs(2*r, output_type='ndarray').T
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    keep = ((lo[a] <= hi[b]) & (lo[b] <= hi[a])).all(axis=1)
    a, b = a[keep], b[keep]
    left, right = triangles[a], triangles[b]
    touch = (left[:, :, None] == right[:, None, :]).all(axis=-1).any(axis=(1, 2))
    left, right = left[~touch], right[~touch]
    e, g = (np.roll(t, 1, axis=1)-t for t in (left, right))
    n, m = np.cross(e[:, 0], e[:, 1]), np.cross(g[:, 0], g[:, 1])
    axes = [n, m]
    for x in e.transpose(1, 0, 2):
        axes.extend([np.cross(x, n), *(np.cross(x, y) for y in g.transpose(1, 0, 2))])
    for y in g.transpose(1, 0, 2):
        axes.append(np.cross(y, m))
    hit = np.ones(len(left), bool)
    for axis in axes:
        u, w = (np.einsum('ijk,ik->ij', t, axis) for t in (left, right))
        hit &= (u.min(axis=1) <= w.max(axis=1)+1.e-10) & (w.min(axis=1) <= u.max(axis=1)+1.e-10)
    return int(hit.sum())


def align(record, volume, basal, *, limit=.7):
    """Adjust the original vertices and rebuild the same subdivision in physical XYZ."""
    if not 0 <= limit <= 1.:
        raise ValueError('Use a normal displacement bound in [0, 1] µm')
    v, f = record['vertices'], record['faces']
    _, normals = _outward_mesh(SimpleNamespace(v=v, f=f))
    peak, quality = sheet_peaks(v, normals, volume)
    source = record['provenance'][:len(v)].copy()
    # Protect even a tube sampled only at an edge midpoint.
    if len(record['provenance']) > len(v):
        refined = record['sample_faces']
        tube = (record['provenance'][refined] == 3).any(axis=1)
        nearby = np.unique(refined[tube])
        source[nearby[nearby < len(v)]] = 3
    shift, trust, target = _displacement(v, f, peak, quality, source, limit)
    def cross(x):
        a, b, c = x[f].transpose(1, 0, 2)
        return np.cross(b-a, c-a)
    before = cross(v)
    for scale in (1., .5, .25, .125, 0.):
        moved = v + normals*(scale*shift[:, None])
        ratio = (cross(moved)*before).sum(axis=1)/(before**2).sum(axis=1)
        if ratio.min() < .5 or _collisions(moved[f]):
            continue
        x, faces = igl.upsample(moved, f, 1)
        distance = igl.signed_distance(x, *basal, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
        if np.all(distance < 0):
            break
    else:
        raise ValueError('Could not validate a nonintersecting lumen inside the basal mesh')
    np.testing.assert_array_equal(faces, record['sample_faces'])
    mesh = dict(vertices=moved, faces=f, sample_xyz=x, sample_faces=faces,
                normals_xyz=vertex_normals(SimpleNamespace(v=x, f=faces), outward=False))
    info = dict(shift=shift*scale, trust=trust, peak=peak, target=target,
                min_area_ratio=ratio.min(), min_clearance=-distance.max(), scale=scale)
    return mesh, info

