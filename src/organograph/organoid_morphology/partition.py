"""Complementary cuts of one unchanged parent membrane, with provenance."""
import numpy as np
from scipy.sparse import csr_matrix, diags, vstack, coo_matrix
from scipy.sparse.csgraph import connected_components
from organograph.crypt_morphology.boundaries import clip_mesh, ClippedPatch, prepare_boundary_family
from organograph.crypt_morphology.patches import extract_patch, surface_moments, triangle_areas
from organograph.crypt_morphology.smoothing import BoundarySmoother
from organograph.crypt_morphology.tilts import cut_geometric_tilt


def topology(vertices, faces):
    """Connectivity, oriented boundaries and Euler characteristic of a surface."""
    f = np.asarray(faces, int)
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    winding = np.bincount(inverse, weights=np.where(directed[:, 0] < directed[:, 1], 1, -1))
    boundary = directed[counts[inverse] == 1]
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(vertices), len(vertices))).tocsr()
    used = np.unique(f)
    loops = []
    if len(boundary):
        if np.any(np.bincount(boundary.ravel(), minlength=len(vertices))[np.unique(boundary)] != 2):
            raise ValueError('Pinched boundary')
        next_vertex = dict(boundary.tolist())
        if len(next_vertex) != len(boundary):
            raise ValueError('Inconsistent boundary winding')
        while next_vertex:
            start = min(next_vertex); loop = [start]; current = next_vertex.pop(start)
            while current != start:
                if current not in next_vertex:
                    raise ValueError('Boundary is not a cycle')
                loop.append(current); current = next_vertex.pop(current)
            loops.append(np.asarray(loop, int))
    return dict(n_components=int(connected_components(graph[used][:, used], directed=False, return_labels=False)),
                euler=int(len(used)-len(edges)+len(f)), boundary_edges=len(boundary),
                nonmanifold_edges=int((counts > 2).sum()), inconsistent_edges=int((winding[counts == 2] != 0).sum()),
                duplicate_faces=int(len(f)-len(np.unique(np.sort(f, axis=1), axis=0))),
                degenerate_faces=int((triangle_areas(vertices, f) <= 0).sum()), loops=loops)


def partition_membrane(vertices, faces, memberships, config, *, variants=None):
    """Replay the existing smoothed crypt cuts and compute their exact complement.

    Returns the villus followed by crypt records. Interpolation always references
    the original parent vertices, including smoother barycenter refinements.
    Each partial source triangle must be owned by at most one crypt.
    """
    variants = [{} for _ in memberships] if variants is None else variants
    if len(variants) != len(memberships):
        raise ValueError('One variant per crypt required')
    cuts = [cut_prepared_crypt(prepare_crypt_cut(vertices, faces, memberships, i, config), variant)
            for i, variant in enumerate(variants)]
    return partition_from_cuts(vertices, faces, cuts)


def prepare_crypt_cut(vertices, faces, memberships, index, config):
    """Prepare reusable smoothing/family state for one crypt on its parent mesh."""
    if config['boundary_smoothing_fraction'] <= 0:
        raise ValueError('This joint exporter requires the existing smoothed-boundary policy')
    patch = extract_patch(vertices, faces, memberships[index])
    radius = surface_moments(patch.vertices, patch.faces)[2]
    others = [x for j, x in enumerate(memberships) if j != index]
    family = prepare_boundary_family(vertices, faces, memberships[index],
        max_displacement=config['max_displacement_fraction']*radius,
        collar_width=config['collar_fraction']*radius,
        forbidden_vertex_ids=np.unique(np.concatenate(others)) if others else ())
    smoother = BoundarySmoother(family, config['boundary_smoothing_fraction']*radius,
                               config['smoothing_max_movement_fraction']*radius, radius)
    return family, smoother, radius


def cut_prepared_crypt(prepared, variant):
    """Cut and smooth once; retain its field for exact complementary assembly."""
    family, smoother, radius = prepared
    patch = family.original
    offset = variant.get('offset_fraction', 0)*radius
    if variant.get('angle_degrees', 0):
        raw, _, level = cut_geometric_tilt(family, variant['angle_degrees'],
            variant.get('direction_degrees', 0), offset=offset, return_level=True)
    elif offset:
        from organograph.crypt_morphology.boundaries import OpeningShift
        shift = OpeningShift('joint', offset)
        level = family.level_set(shift); raw = family.cut(shift)
    else:
        level = family.signed_distance
        raw = ClippedPatch(patch, csr_matrix((np.ones(len(patch.vertices)),
            (np.arange(len(patch.vertices)), patch.source_vertex_ids)),
            shape=(len(patch.vertices), len(family.vertices))))
    cut, info, field = smoother.smooth(level, raw, return_field=True)
    flat = np.flatnonzero((family.signed_distance[family.faces] == 0).all(axis=1))
    part = dict(vertices=cut.patch.vertices, faces=cut.patch.faces, interpolation=cut.interpolation,
                source_face_ids=cut.patch.source_face_ids, boundary=cut.patch.boundary, smoothing=info)
    return part, field, flat


def partition_from_cuts(vertices, faces, cuts):
    """Assemble cached cuts and their exact complement on an unchanged parent."""
    v, f = np.asarray(vertices), np.asarray(faces)
    crypts, fields, extra_faces = map(list, zip(*cuts))
    refined = np.unique(np.concatenate(extra_faces))
    n = len(v)
    interpolation = vstack([diags(np.ones(n)), csr_matrix((np.full(3*len(refined), 1/3),
        (np.repeat(np.arange(len(refined)), 3), f[refined].ravel())), shape=(len(refined), n))], format='csr')
    keep = np.ones(len(f), bool); keep[refined] = False
    centers = n+np.arange(len(refined))
    rf = np.vstack([f[keep], *[np.column_stack([f[refined, j], f[refined, (j+1)%3], centers]) for j in range(3)]])
    parents = np.r_[np.flatnonzero(keep), np.tile(refined, 3)]
    rv = interpolation @ v
    all_fields = []
    for flat, field in zip(extra_faces, fields):
        shared = np.asarray(interpolation @ field[:n])
        shared[n+np.searchsorted(refined, flat)] = field[n:]
        all_fields.append(shared)
    values = np.stack(all_fields)[:, rf]
    active = values.min(axis=2) < 0
    if (active.sum(axis=0) > 1).any():
        raise ValueError('Multiple crypts enter the same source triangle')
    owner = active.argmax(axis=0)
    selected = values[owner, np.arange(len(rf))]
    # A face with no crypt interior is entirely villus, even where all corners
    # of another field are exactly zero.
    selected[~active.any(axis=0)] = 1.
    body = clip_mesh(rv, rf, -selected)
    body['interpolation'] = body['interpolation'] @ interpolation
    body['source_face_ids'] = parents[body['source_face_ids']]
    audit = topology(body['vertices'], body['faces'])
    if (audit['n_components'] != 1 or audit['euler'] != 2-len(crypts) or len(audit['loops']) != len(crypts)
        or audit['nonmanifold_edges'] or audit['inconsistent_edges']):
        raise ValueError('Complement is not a sphere with one hole per crypt: '+str({k:x for k,x in audit.items() if k != 'loops'}))
    body['boundaries'] = audit.pop('loops'); body['topology'] = audit
    parts = [body]+crypts
    assembled = weld_partition(parts, v)
    total = sum(triangle_areas(p['vertices'], p['faces']).sum() for p in parts)
    area = triangle_areas(v, f).sum()
    assembled['area_relative_error'] = float(abs(total/area-1))
    if assembled['area_relative_error'] > 1e-8:
        raise ValueError('Partition does not conserve parent area')
    return parts, assembled


def weld_partition(parts, parent_vertices):
    """Weld shared source interpolation records; no nearest-point mesh repair."""
    points, lookup, faces, labels = [], {}, [], []
    for part_index, part in enumerate(parts):
        matrix = part['interpolation'].tocsr(); matrix.sort_indices()
        mapping = np.empty(matrix.shape[0], int)
        for i in range(matrix.shape[0]):
            a, b = matrix.indptr[i:i+2]; ids, weights = matrix.indices[a:b], matrix.data[a:b]
            valid = weights > 1e-12; ids, weights = ids[valid], weights[valid]
            key = tuple(zip(ids.tolist(), np.round(weights, 11).tolist()))
            if key not in lookup:
                lookup[key] = len(points); points.append(weights @ parent_vertices[ids])
            mapping[i] = lookup[key]
        faces.extend(mapping[part['faces']]); labels.extend([part_index]*len(part['faces']))
    v, f = np.asarray(points), np.asarray(faces)
    audit = topology(v, f); audit.pop('loops')
    if any(audit[k] for k in ['boundary_edges', 'nonmanifold_edges', 'inconsistent_edges', 'duplicate_faces', 'degenerate_faces']) or audit['euler'] != 2 or audit['n_components'] != 1:
        raise ValueError('Partition does not weld to an oriented closed sphere: '+str(audit))
    return dict(vertices=v, faces=f, component=np.asarray(labels), topology=audit)
