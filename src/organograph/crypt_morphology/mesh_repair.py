"""Conservative edge flips for tiny sliver faces with anomalous normals.

No vertex is moved, inserted or removed. Only two face slots change per flip;
vertex-indexed cell memberships and scalar fields therefore retain their meaning.
Normal outliers alone are insufficient: small area, poor triangle quality, a
better oriented replacement, bounded surface change and local intersection checks
are all required. Unresolved candidates are reported rather than silently dropped.
"""
from dataclasses import asdict, dataclass
import numpy as np

from .mesh_quality import _mesh, mesh_intersections


@dataclass(frozen=True)
class MeshRepairConfig:
    max_quality: float = .1
    max_area_ratio: float = .1
    max_normal_cosine: float = .8
    min_replacement_quality: float = .08
    min_replacement_normal_cosine: float = .8
    max_surface_change_edge_fraction: float = .05
    max_local_area_change: float = .05
    max_passes: int = 5

    def __post_init__(self):
        if any(not np.isfinite(x) or not 0 < x < 1 for k, x in asdict(self).items() if k != 'max_passes'):
            raise ValueError('Repair thresholds must be finite and between zero and one')
        if self.max_passes < 1:
            raise ValueError('max_passes must be positive')


def face_geometry(vertices, faces):
    p = np.asarray(vertices)[faces]
    cross = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    normals = np.divide(cross, twice_area[:, None], out=np.zeros_like(cross), where=twice_area[:, None] > 0)
    edges2 = np.sum((p-np.roll(p, 1, axis=1))**2, axis=2)
    quality = np.divide(2*np.sqrt(3)*twice_area, edges2.sum(axis=1),
                        out=np.zeros(len(p)), where=edges2.sum(axis=1) > 0)
    return normals, twice_area/2, quality


def defect_candidates(vertices, faces, config=None):
    """Find small, skinny faces whose normals disagree with their vertex neighborhood."""
    config = MeshRepairConfig() if config is None else config
    v, f = _mesh(vertices, faces)
    normals, area, quality = face_geometry(v, f)
    summed = np.zeros_like(v)
    for j in range(3):
        np.add.at(summed, f[:, j], area[:, None]*normals)
    neighborhood = summed[f].sum(axis=1)-3*area[:, None]*normals
    lengths = np.linalg.norm(neighborhood, axis=1)
    reference = np.divide(neighborhood, lengths[:, None], out=np.zeros_like(neighborhood), where=lengths[:, None] > 0)
    cosine = np.einsum('ij,ij->i', normals, reference)
    preliminary = np.flatnonzero((quality < config.max_quality) & (cosine < config.max_normal_cosine) & (lengths > 0))
    result = []
    for i in preliminary:
        neighbors = (np.isin(f, f[i]).any(axis=1)) & (np.arange(len(f)) != i)
        median = float(np.median(area[neighbors])) if neighbors.any() else 0.
        if median > 0 and area[i] < config.max_area_ratio*median:
            result.append(dict(face_id=int(i), quality=float(quality[i]), area=float(area[i]),
                area_fraction=float(area[i]/area.sum()), area_ratio=float(area[i]/median),
                normal_cosine=float(cosine[i]), reference_normal=reference[i].tolist()))
    return result


def _edge_map(faces):
    result = {}
    for i, face in enumerate(faces):
        for j in range(3):
            key = tuple(sorted((int(face[j]), int(face[(j+1) % 3]))))
            result.setdefault(key, []).append(i)
    return result


def _sampled_distance(v, before, after):
    import igl
    bary = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0],
                     [0, .5, .5], [.5, 0, .5], [1/3]*3])
    distances = []
    for a, b in [(before, after), (after, before)]:
        points = np.einsum('qa,fad->fqd', bary, v[a]).reshape(-1, 3)
        distances.append(float(np.sqrt(np.maximum(igl.point_mesh_squared_distance(points, v, b)[0], 0)).max()))
    return max(distances)


def _local_intersections(v, f, changed):
    p = v[f[changed]].reshape(-1, 3)
    lo, hi = p.min(axis=0), p.max(axis=0)
    triangles = v[f]
    nearby = np.flatnonzero((triangles.max(axis=1) >= lo).all(axis=1) &
                            (triangles.min(axis=1) <= hi).all(axis=1))
    used, inverse = np.unique(f[nearby], return_inverse=True)
    hits = mesh_intersections(v[used], inverse.reshape(-1, 3))
    return nearby[hits][np.isin(nearby[hits], changed).any(axis=1)] if len(hits) else np.empty((0, 2), int)


def repair_mesh(vertices, faces, config=None):
    """Return repaired faces and a complete audit; the input arrays are unchanged."""
    config = MeshRepairConfig() if config is None else config
    v, original = _mesh(vertices, faces)
    f = original.copy()
    initial = defect_candidates(v, f, config)
    repairs, rejected = [], []
    if initial:
        edges = _edge_map(f)
        # A nonmanifold region elsewhere must not prevent repair of an ordinary
        # two-face edge. Such source edges are never flipped and are audited below.
        for iteration in range(config.max_passes):
            candidates = defect_candidates(v, f, config)
            changed_in_pass = False
            for candidate in sorted(candidates, key=lambda c: (c['normal_cosine'], c['quality'], c['face_id'])):
                i = candidate['face_id']
                # A preceding flip may already have repaired this face.
                current = {c['face_id']: c for c in defect_candidates(v, f, config)}
                if i not in current:
                    continue
                candidate = current[i]
                reference = np.asarray(candidate['reference_normal'])
                face = f[i].copy()
                alternatives, reasons = [], []
                for j in range(3):
                    a, b, c = map(int, np.roll(face, -j))
                    adjacent = edges.get(tuple(sorted((a, b))), [])
                    if len(adjacent) != 2:
                        reasons.append('boundary_edge'); continue
                    k = next(x for x in adjacent if x != i)
                    other = f[k]
                    orientation = any(other[h] == b and other[(h+1) % 3] == a for h in range(3))
                    if not orientation:
                        reasons.append('inconsistent_source_winding'); continue
                    d = next(int(x) for x in other if x not in (a, b))
                    if d == c or tuple(sorted((c, d))) in edges:
                        reasons.append('replacement_edge_exists'); continue
                    new = np.array([[c, d, b], [d, c, a]])
                    before = f[[i, k]].copy()
                    normals, area, quality = face_geometry(v, new)
                    _, old_area, old_quality = face_geometry(v, before)
                    area_change = abs(float(area.sum()/old_area.sum()-1))
                    if quality.min() < max(config.min_replacement_quality, old_quality.min()*1.05) or np.min(normals @ reference) < config.min_replacement_normal_cosine:
                        reasons.append('replacement_quality_or_orientation'); continue
                    if area_change > config.max_local_area_change:
                        reasons.append('local_area_change'); continue
                    length = float(np.median(np.linalg.norm(v[before]-np.roll(v[before], 1, axis=1), axis=2)))
                    distance = _sampled_distance(v, before, new)
                    if distance > config.max_surface_change_edge_fraction*length:
                        reasons.append('surface_displacement'); continue
                    proposed = f.copy(); proposed[[i, k]] = new
                    if len(_local_intersections(v, proposed, [i, k])):
                        reasons.append('replacement_intersection'); continue
                    alternatives.append((float(quality.min()), k, new, before, distance, area_change))
                if not alternatives:
                    rejected.append(dict(face_id=i, pass_index=iteration, reasons=sorted(set(reasons))))
                    continue
                quality, k, new, before, distance, area_change = max(alternatives, key=lambda x: x[0])
                f[[i, k]] = new
                for fid, old_face, new_face in zip([i, k], before, new):
                    for h in range(3):
                        key = tuple(sorted((int(old_face[h]), int(old_face[(h+1) % 3]))))
                        edges[key].remove(fid)
                        if not edges[key]: del edges[key]
                    for h in range(3):
                        key = tuple(sorted((int(new_face[h]), int(new_face[(h+1) % 3]))))
                        edges.setdefault(key, []).append(fid)
                repairs.append(dict(candidate=candidate, changed_face_ids=[i, k], old_faces=before.tolist(),
                    new_faces=new.tolist(), min_new_quality=quality, sampled_surface_change=distance,
                    local_area_change=area_change, pass_index=iteration))
                changed_in_pass = True
            if not changed_in_pass:
                break
    remaining = defect_candidates(v, f, config)
    _, old_area, _ = face_geometry(v, original)
    _, new_area, _ = face_geometry(v, f)
    return f, dict(config=asdict(config), n_vertices=len(v), n_faces=len(f),
        candidates_before=initial, candidates_after=remaining, repairs=repairs, rejected_attempts=rejected,
        n_repairs=len(repairs), n_unresolved=len(remaining), vertex_positions_unchanged=True,
        face_count_unchanged=True, area_relative_change=float(new_area.sum()/old_area.sum()-1),
        source_nonmanifold_edges=sum(len(ids) > 2 for ids in _edge_map(original).values()) if initial else None,
        max_sampled_surface_change=max((r['sampled_surface_change'] for r in repairs), default=0.),
        surface_check='Symmetric triangle vertex/edge-midpoint/centroid sampling; not an exact Hausdorff bound')
