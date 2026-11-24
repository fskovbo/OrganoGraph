"""Five compact crypt descriptors from surface moments and a virtual rim closure.

The membrane is never altered. Its area excludes the closure; volume includes
it. Inputs must be a consistently oriented, embedded triangular disk with its
ordered boundary. This fast routine does not certify surface self-intersections.
"""
import numpy as np
from .patches import surface_moments, triangle_areas

SCHEMA = 'compact_crypt_morphology_v1'
# group, analysis transform, physical definition
FEATURES = {
    'elongation': ('proportions', 'log', 'sqrt(lambda1 / lambda2), lambda1 >= lambda2 >= lambda3'),
    'flatness': ('proportions', 'log', 'sqrt(lambda3 / lambda1); global flatness, not a cross-section'),
    'hemisphere_compactness': ('compactness', 'log', 'cbrt(18*pi*enclosed_volume**2) / membrane_area; hemisphere = 1'),
    'relative_opening_size': ('opening', 'log', 'sqrt(projected_opening_area/pi) / cbrt(3*enclosed_volume/(2*pi)); hemisphere = 1'),
    'transverse_rms_size': ('extent', 'log', 'sqrt(lambda2 + lambda3) in mesh units; optionally divided by surface RMS radius'),
}


def _cross2(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def _simple_loop(xy):
    """Reject crossing/touching nonadjacent segments, including collinear ones."""
    end = np.roll(xy, -1, axis=0)
    edge = end-xy
    delta = xy[None]-xy[:, None]
    a = _cross2(edge[:, None], delta)
    b = _cross2(edge[:, None], end[None]-xy[:, None])
    c = _cross2(edge[None], -delta)
    d = _cross2(edge[None], end[:, None]-xy[None])
    eps = 1e-13
    overlap = ((np.maximum(np.minimum(xy, end)[:, None], np.minimum(xy, end)[None])
                <= np.minimum(np.maximum(xy, end)[:, None], np.maximum(xy, end)[None])+eps).all(-1))
    hit = overlap & (a*b <= eps**2) & (c*d <= eps**2)
    n = len(xy);i, j = np.indices((n, n))
    adjacent = (i == j) | ((i-j) % n == 1) | ((j-i) % n == 1)
    return not np.any(hit & ~adjacent)


def _ear_cap(rim, xy):
    """Triangulate a simple concave projected rim, lifting its original vertices.

    An intrinsic ordering makes the fallback independent of rim start/direction
    and rigid pose, except exact geometric ties. No new dependency is required.
    """
    radius2 = np.sum((rim-rim.mean(0))**2, axis=1)
    starts = np.flatnonzero(np.isclose(radius2, radius2.max(), rtol=0, atol=1e-12))
    orders = [(start+direction*np.arange(len(rim))) % len(rim) for start in starts for direction in (1, -1)]
    def key(order):
        distances = np.sum((np.roll(rim[order], -1, axis=0)-rim[order])**2, axis=1)
        return tuple(np.round(np.column_stack([radius2[order], distances]).ravel(), 12))
    order = max(orders, key=key);points = xy[order];remaining = list(range(len(order)));triangles = []
    sign = np.sign(_cross2(points, np.roll(points, -1, axis=0)).sum())
    while len(remaining) > 3:
        for pos, b in enumerate(remaining):
            a, c = remaining[pos-1], remaining[(pos+1) % len(remaining)]
            if sign*_cross2(points[b]-points[a], points[c]-points[a]) <= 1e-14:
                continue
            others = [i for i in remaining if i not in (a, b, c)]
            p = points[others]
            inside = ((sign*_cross2(points[b]-points[a], p-points[a]) >= -1e-14)
                      & (sign*_cross2(points[c]-points[b], p-points[b]) >= -1e-14)
                      & (sign*_cross2(points[a]-points[c], p-points[c]) >= -1e-14))
            if not inside.any():
                triangles.append([a, b, c]);remaining.pop(pos);break
        else:
            raise ValueError('Projected rim cannot be triangulated without degenerate ears')
    triangles.append(remaining)
    return rim[order[np.asarray(triangles)]]


def _opening_cap(rim):
    end = np.roll(rim, -1, axis=0);lengths = np.linalg.norm(end-rim, axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError('Repeated or degenerate rim edge')
    w = lengths/lengths.sum();center = np.sum(w[:, None]*(rim+end)/2, axis=0)
    a, b = rim-center, end-center
    # Exact arclength moments, independent of boundary vertex density.
    covariance = (np.einsum('n,ni,nj->ij', w, a, a)+np.einsum('n,ni,nj->ij', w, b, b))/3
    covariance += (np.einsum('n,ni,nj->ij', w, a, b)+np.einsum('n,ni,nj->ij', w, b, a))/6
    ev, axes = np.linalg.eigh(covariance)
    if ev[1] <= 1e-12:
        raise ValueError('Opening has no stable projected area')
    xy = a@axes[:, 1:];next_xy = np.roll(xy, -1, axis=0)
    crosses = _cross2(xy, next_xy);signed_area = crosses.sum()/2
    if abs(signed_area) <= 1e-12:
        raise ValueError('Opening has zero projected area')
    sign = np.sign(signed_area)
    angles = np.arctan2(crosses, np.sum(xy*next_xy, axis=1))
    star = ((sign*crosses > 1e-14).all() and abs(abs(angles.sum())-2*np.pi) < 1e-8)
    if star:
        cap = np.stack([np.broadcast_to(center, rim.shape), rim, end], axis=1)
        method = 'arclength_centroid_fan'
    else:
        if not _simple_loop(xy):
            raise ValueError('Opening projection crosses or touches itself')
        cap = _ear_cap(rim, xy);method = 'projected_ear_triangulation'
    return cap, abs(signed_area), method


def mesh_morphometrics(vertices, faces, boundary, *, normalize_size=False):
    """Return exactly five features and separate audit/quality diagnostics.

    Lambda values are area-covariance eigenvalues of the ORIGINAL open membrane.
    ``normalize_size=True`` divides only transverse RMS size by the surface RMS
    radius. The other four descriptors are already invariant to uniform scale.

    Volume uses a rim-centroid fan when its projection is star-shaped; otherwise
    a simple projected polygon is ear-triangulated and lifted to the actual rim.
    Closure failure leaves the two volume-derived features NaN with an explicit
    reason. No invalid volume is replaced by an ellipsoid/convex-hull estimate.
    The caller must ensure the virtual closure does not intersect the membrane.
    """
    v = np.asarray(vertices, float);f = np.asarray(faces);boundary = np.asarray(boundary)
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError('Expected finite vertices of shape (N,3)')
    if f.ndim != 2 or f.shape[1] != 3 or not np.issubdtype(f.dtype, np.integer) or not f.size or f.min() < 0 or f.max() >= len(v):
        raise ValueError('Expected valid triangle indices')
    if boundary.ndim != 1 or not np.issubdtype(boundary.dtype, np.integer) or len(boundary) < 3 or len(np.unique(boundary)) != len(boundary) or boundary.min() < 0 or boundary.max() >= len(v):
        raise ValueError('Expected an ordered loop of distinct boundary indices')
    area, center, radius = surface_moments(v, f)
    if radius <= 0:
        raise ValueError('Surface has zero RMS radius')
    vn = (v-center)/radius;tri = vn[f];areas = triangle_areas(vn, f);s = tri.sum(1)
    covariance = (np.einsum('n,nai,naj->ij', areas, tri, tri)+np.einsum('n,ni,nj->ij', areas, s, s))/(12*areas.sum())
    ev = np.maximum(np.linalg.eigvalsh(covariance), 0.)
    if ev[1] <= 1e-14:
        raise ValueError('Surface covariance has fewer than two spatial directions')
    features = dict(elongation=float(np.sqrt(ev[2]/ev[1])), flatness=float(np.sqrt(ev[0]/ev[2])),
        hemisphere_compactness=np.nan, relative_opening_size=np.nan,
        transverse_rms_size=float(np.sqrt(ev[0]+ev[1])*(1. if normalize_size else radius)))
    edges = np.roll(tri, -1, axis=1)-tri
    diagnostic = dict(schema=SCHEMA, n_vertices=len(v), n_faces=len(f), size_normalized=bool(normalize_size),
        surface_area=area, rms_radius=radius, enclosed_volume=np.nan, opening_area=np.nan,
        edge_median_relative=float(np.median(np.linalg.norm(edges, axis=2))),
        closure_method='unavailable', closure_error='')
    try:
        cap, opening_area, method = _opening_cap(vn[boundary])
        surface_vector = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]).sum(0)
        cap_vector = np.cross(cap[:, 1]-cap[:, 0], cap[:, 2]-cap[:, 0]).sum(0)
        sign = np.sign(surface_vector@cap_vector)
        if not np.allclose(surface_vector, sign*cap_vector, rtol=1e-7, atol=1e-9):
            raise ValueError('Rim does not close the oriented membrane area vector')
        tetrahedra = lambda t: np.einsum('ij,ij->i', t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()/6
        volume = abs(tetrahedra(tri)-sign*tetrahedra(cap))
        if not np.isfinite(volume) or volume <= 1e-12:
            raise ValueError('Closure gives zero or nonfinite volume')
        features['hemisphere_compactness'] = float(np.cbrt(18*np.pi*volume**2)/areas.sum())
        features['relative_opening_size'] = float(np.sqrt(opening_area/np.pi)/np.cbrt(3*volume/(2*np.pi)))
        diagnostic.update(enclosed_volume=float(volume*radius**3), opening_area=float(opening_area*radius**2), closure_method=method)
    except ValueError as error:
        diagnostic['closure_error'] = str(error)
    return features, diagnostic


def transform_features(values, names):
    """Log-transform the five positive descriptors for downstream analysis."""
    x = np.asarray(values, float)
    if x.ndim != 2 or x.shape[1] != len(names):
        raise ValueError('One column per descriptor required')
    unknown = set(names)-FEATURES.keys()
    if unknown:
        raise ValueError(f'Unknown or retired descriptors: {sorted(unknown)}')
    return np.where(x > 0, np.log(np.maximum(x, 1e-300)), np.nan)
