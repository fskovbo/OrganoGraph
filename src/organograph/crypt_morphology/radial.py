"""Mesh-only feasibility tests for a positive, single-valued radial surface.

The open source patch is never capped, smoothed, or reconstructed from its cap
coefficients. A radius is allowed on the patch's own angular domain. This is NOT
a claim that its angular boundary is a circle or that a truncated harmonic fit
is accurate. All tolerances below apply to the supplied piecewise-linear mesh.
"""
from __future__ import annotations

import numpy as np
import warnings
from scipy.optimize import linprog, OptimizeWarning
from scipy.spatial import ConvexHull

from .datatypes import SurfacePatch
from .mesh_quality import _overlapping_face_pairs
from .patches import surface_moments
from .tilts import opening_frame


def _linprog(*args, **kwargs):
    # SciPy forwards this HiGHS option but warns because its own wrapper does
    # not enumerate it. One solver thread avoids oversubscription in batch jobs.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options detected.*', category=OptimizeWarning)
        return linprog(*args, **kwargs, method='highs',
                       options={'threads': 1, 'primal_feasibility_tolerance': 1e-9})


def _planes(vertices, faces):
    p = np.asarray(vertices, float)[np.asarray(faces, int)]
    normals = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    twice_area = np.linalg.norm(normals, axis=1)
    if np.any(twice_area <= 1e-14):
        raise ValueError('Degenerate source triangles')
    normals /= twice_area[:, None]
    return normals, np.einsum('ij,ij->i', normals, p[:, 0]), twice_area/2


def find_radial_origin(vertices, faces, *, tolerance=1e-8):
    """Maximize the minimum face-plane clearance inside the mesh convex hull.

    Inputs must already be centered and scaled to RMS radius one. For coherently
    wound faces, an injective, nondegenerate radial projection must have the
    same sign of n.(face-origin) on every face. Both signs are considered if
    needed. These linear inequalities are necessary, not a global certificate:
    angular overlaps must still be checked.

    The convex hull confines the preferred origin to the crypt's spatial extent;
    it does not add any surface or lid. If this search fails, an unrestricted
    feasibility LP tests whether any origin can meet the strict inequalities.
    A failed hull search alone is never reported as global infeasibility.
    """
    v = np.asarray(vertices, float)
    n, b, area = _planes(v, faces)
    hull = ConvexHull(v).equations
    preferred_sign = 1 if area @ b >= 0 else -1
    candidates = []
    for sign in (preferred_sign, -preferred_sign):
        a = np.vstack([np.column_stack([sign*n, np.ones(len(n))]),
                       np.column_stack([hull[:, :3], np.zeros(len(hull))])])
        rhs = np.r_[sign*b, -hull[:, 3]]
        result = _linprog([0, 0, 0, -1], A_ub=a, b_ub=rhs, bounds=[(None, None)]*4)
        if not result.success:
            raise RuntimeError('Origin optimization: '+result.message)
        margin = float(np.min(sign*(b-n @ result.x[:3])))
        candidates.append((margin, result.x[:3], sign))
        if margin > tolerance:
            break
    margin, origin, sign = max(candidates, key=lambda x: x[0])
    info = dict(origin_search='convex_hull', optimized_margin=margin,
                unrestricted_status='not_needed', orientation_sign=int(sign))
    if margin > tolerance:
        return origin, info
    # Minimize L1 distance from the surface centroid, without a spatial bound.
    for other_sign in (preferred_sign, -preferred_sign):
        a = np.vstack([np.column_stack([other_sign*n, np.zeros_like(n)]),
                       np.column_stack([np.eye(3), -np.eye(3)]),
                       np.column_stack([-np.eye(3), -np.eye(3)])])
        rhs = np.r_[other_sign*b-10*tolerance, np.zeros(6)]
        result = _linprog([0, 0, 0, 1, 1, 1], A_ub=a, b_ub=rhs,
                          bounds=[(None, None)]*3+[(0, None)]*3)
        if result.success:
            test_origin = result.x[:3]
            clearance = float(np.min(other_sign*(b-n @ test_origin)))
            if clearance > tolerance:
                return test_origin, dict(info, origin_search='unrestricted',
                    unrestricted_status='feasible', orientation_sign=int(other_sign),
                    optimized_margin=clearance)
            raise RuntimeError('Unrestricted LP did not meet the checked clearance')
        if result.status != 2:
            raise RuntimeError('Unrestricted origin search: '+result.message)
    return origin, dict(info, unrestricted_status='infeasible_at_tolerance')


def _clip_polygon(poly, normal, offset):
    """Clip a convex polygon to normal.p + offset >= 0."""
    if not len(poly):
        return poly
    value = poly @ normal+offset
    inside = value >= 0
    if inside.all():
        return poly
    if not inside.any():
        return np.empty((0, poly.shape[1]))
    output = []
    for i, point in enumerate(poly):
        j = (i+1) % len(poly)
        if inside[i]:
            output.append(point)
        if inside[i] != inside[j]:
            output.append(point+(poly[j]-point)*value[i]/(value[i]-value[j]))
    return np.asarray(output)


def angular_chart_triangles(vertices, faces, origin):
    """Project triangle ray cones onto six cube charts, with exact clipping.

    Each chart fixes a signed coordinate to one and bounds the other two by
    [-1,1]. Rays, not chords of a sphere, are compared. Most triangles lie in a
    single chart. Only triangles crossing chart boundaries require clipping.
    Returns six (2D triangles, source face IDs) pairs.
    """
    p = (np.asarray(vertices)-origin)[faces]
    lengths = np.linalg.norm(p, axis=2)
    if np.any(lengths <= 1e-12):
        raise ValueError('Origin coincides with a source vertex')
    axis = np.argmax(np.abs(p), axis=2)
    dominant = np.take_along_axis(p, axis[:, :, None], axis=2)[:, :, 0]
    chart = 2*axis+(dominant < 0)
    single = (chart == chart[:, :1]).all(axis=1)
    crossing = np.flatnonzero(~single)
    for code in range(6):
        axis, sign = code//2, (1 if code % 2 == 0 else -1)
        free = [i for i in range(3) if i != axis]
        ids = np.flatnonzero(single & (chart[:, 0] == code))
        direct = p[ids][:, :, free]/(sign*p[ids, :, axis, None])
        triangles, source = [direct], [ids]
        planes = np.array([sign*np.eye(3)[axis]+s*np.eye(3)[other]
                           for other in free for s in (-1, 1)])
        for face_id in crossing:
            tri = p[face_id]
            # Clip the ORIGINAL triangle against the cube chart's four cone
            # planes. Intersecting edge-plane equations instead is ill-conditioned
            # for skinny cut triangles and can move their shared vertices.
            if np.any(np.max(tri @ planes.T, axis=0) < 0):
                continue
            polygon = tri.copy()
            for plane in planes:
                polygon = _clip_polygon(polygon, plane, 0.)
                if len(polygon) < 3:
                    break
            if len(polygon) >= 3:
                polygon = polygon[:, free]/(sign*polygon[:, axis, None])
                pieces = np.array([[polygon[0], polygon[j], polygon[j+1]]
                                   for j in range(1, len(polygon)-1)])
                triangles.append(pieces)
                source.append(np.full(len(pieces), face_id, int))
        triangles, source = np.concatenate(triangles), np.concatenate(source)
        area2 = np.abs(np.linalg.det(triangles[:, 1:]-triangles[:, :1]))
        keep = area2 > 1e-18  # Only numerical chart slivers are removed.
        yield triangles[keep], source[keep]


def radial_overlap_pairs(vertices, faces, origin, *, tolerance=1e-10):
    """Find positive-area overlaps between radial projections of source faces.

    A cube chart is a gnomonic projection: ray cones become planar polygons.
    AABB candidates are checked by triangle separating axes, using strict
    overlap so ordinary common edges/vertices are not mistaken for failures.
    No finite ray sampling is used. Chart slivers <=1e-18 in twice-area and
    overlaps <= tolerance times the pair extent can be missed. Zero-area
    tangencies are not certified by this diagnostic.
    """
    found = []
    for tri, ids in angular_chart_triangles(vertices, faces, origin):
        if len(tri) < 2:
            continue
        lower, upper = tri.min(axis=1), tri.max(axis=1)
        bounds = np.column_stack([lower, np.zeros(len(tri)), upper, np.zeros(len(tri))])
        pairs = _overlapping_face_pairs(bounds, np.arange(len(tri)))
        pairs = pairs[ids[pairs[:, 0]] != ids[pairs[:, 1]]]
        for start in range(0, len(pairs), 8192):
            pair = pairs[start:start+8192]
            a, b = tri[pair[:, 0]], tri[pair[:, 1]]
            both = np.concatenate([a, b], axis=1)
            extent = np.linalg.norm(np.ptp(both, axis=1), axis=1)
            center = both.mean(axis=1)
            a, b = (a-center[:, None])/extent[:, None, None], (b-center[:, None])/extent[:, None, None]
            edges = np.concatenate([np.roll(a, -1, axis=1)-a, np.roll(b, -1, axis=1)-b], axis=1)
            axes = np.stack([-edges[:, :, 1], edges[:, :, 0]], axis=2)
            length = np.linalg.norm(axes, axis=2)
            axes = np.divide(axes, length[:, :, None], out=np.zeros_like(axes), where=length[:, :, None] > 1e-15)
            pa, pb = np.einsum('pvd,pad->pav', a, axes), np.einsum('pvd,pad->pav', b, axes)
            overlap = np.minimum(pa.max(axis=2), pb.max(axis=2))-np.maximum(pa.min(axis=2), pb.min(axis=2))
            hit = ((overlap > tolerance) | (length <= 1e-15)).all(axis=1)
            if hit.any():
                found.append(np.sort(ids[pair[hit]], axis=1))
    return np.unique(np.concatenate(found), axis=0) if found else np.empty((0, 2), int)


def origin_metrics(vertices, faces, boundary, origin, *, tolerance=1e-8,
                   check_overlaps=True):
    """Assess an origin in centered, unit-RMS coordinates; no shape is altered."""
    n, b, area = _planes(vertices, faces)
    clearance = b-n @ origin
    sign = 1 if area @ clearance >= 0 else -1
    clearance *= sign
    local = bool(np.min(clearance) > tolerance)
    wrong = clearance < -tolerance
    grazing = np.abs(clearance) <= tolerance
    pairs = radial_overlap_pairs(vertices, faces, origin) if local and check_overlaps else None
    radius = np.linalg.norm(vertices-origin, axis=1)
    rim = vertices[boundary]-origin
    lengths = np.linalg.norm(np.roll(vertices[boundary], -1, axis=0)-vertices[boundary], axis=1)
    weights = (lengths+np.roll(lengths, 1))/2
    weights /= weights.sum()
    directions = rim/np.linalg.norm(rim, axis=1)[:, None]
    mean = weights @ directions
    delta = directions-mean
    _, vectors = np.linalg.eigh((delta*weights[:, None]).T @ delta)
    axis = vectors[:, 0]
    if axis @ (vertices.mean(axis=0)-origin) < 0:
        axis = -axis
    angles = np.arccos(np.clip(directions @ axis, -1, 1))
    angle = weights @ angles
    return dict(local_radial=local, min_clearance_relative=float(clearance.min()),
                reversed_area_fraction=float(area[wrong].sum()/area.sum()),
                grazing_area_fraction=float(area[grazing].sum()/area.sum()),
                orientation_sign=sign, min_radius_relative=float(radius.min()),
                origin_distance_relative=float(np.linalg.norm(origin)),
                overlap_pairs=(len(pairs) if pairs is not None else None),
                overlap_check=('cube_charts_all_faces' if pairs is not None else 'not_run'),
                radial_pass=bool(local and pairs is not None and not len(pairs)),
                rim_cone_angle_degrees=float(np.rad2deg(angle)),
                rim_cone_rms_degrees=float(np.rad2deg(np.sqrt(weights @ (angles-angle)**2))),
                rim_cone_max_degrees=float(np.rad2deg(np.max(np.abs(angles-angle)))))


def analyze_radial_patch(vertices, faces, boundary, *, tolerance=1e-8):
    """Compare surface centroid, opening centroid and optimized mesh-only origins.

    Geometry is normalized only for numerical tolerances. Reported origins are
    restored to original coordinates. Scale normalization does not change radial
    feasibility. The caller must provide a consistently wound topological disk
    (the dataset export already validates this).
    """
    v, f, boundary = np.asarray(vertices, float), np.asarray(faces, int), np.asarray(boundary, int)
    _, center, scale = surface_moments(v, f)
    normalized = (v-center)/scale
    patch = SurfacePatch(normalized, f, np.arange(len(v)), np.arange(len(f)), boundary, np.empty(0, int))
    frame = opening_frame(patch)
    optimized, search = find_radial_origin(normalized, f, tolerance=tolerance)
    rows = []
    for name, origin in [('surface_centroid', np.zeros(3)), ('opening_centroid', frame.center),
                         ('optimized', optimized)]:
        metrics = origin_metrics(normalized, f, boundary, origin, tolerance=tolerance)
        original = origin*scale+center
        row = dict(origin_method=name, origin_x=float(original[0]), origin_y=float(original[1]),
                   origin_z=float(original[2]), rms_radius=scale, n_faces=len(f), **metrics)
        row.update(search if name == 'optimized' else {})
        rows.append(row)
    return rows
