"""Inspectable, experimental membrane segmentation on a triangular surface.

All lengths/areas use the input mesh's physical coordinates (µm/µm²). The
partition is vertex-labelled; within each face, barycentric wedges give an
explicit gap-free surface partition. Corners are shared triple-label face
centres. Refinement moves these corners/edges discretely by changing labels,
not by fitting independent flat polygons. Confidence is a heuristic, not a
calibrated probability. Nuclei enter only through a supplied fallback partition.
"""
from dataclasses import dataclass, asdict
import heapq

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import cg


@dataclass(frozen=True)
class FitParameters:
    smoothing_um: float = 0.65
    seed_prominence: float = 0.10
    seed_spacing_um: float = 3.0
    seed_max_evidence: float = 0.55
    merge_below: float = 0.30
    min_area_um2: float = 18.0
    max_area_um2: float = 240.0
    refinement_passes: int = 4
    length_penalty: float = 0.18
    side_penalty: float = 0.08
    area_penalty: float = 0.30
    support_threshold: float = 0.40
    min_boundary_support: float = 0.45
    max_gap_um: float = 6.0
    confidence_threshold: float = 0.55
    min_raw_quality: float = 0.15
    transition_um: float = 3.0
    shape_index_penalty: float = 0.

    def __post_init__(self):
        values = asdict(self)
        if not all(np.isfinite(v) and v >= 0 for v in values.values()):
            raise ValueError('Parameters must be finite and nonnegative')
        for key in ('seed_max_evidence', 'merge_below', 'support_threshold',
                    'min_boundary_support', 'confidence_threshold', 'min_raw_quality'):
            if values[key] > 1:
                raise ValueError(f'{key} must be in [0, 1]')
        if self.smoothing_um <= 0 or self.seed_spacing_um <= 0 or not 0 < self.min_area_um2 < self.max_area_um2:
            raise ValueError('Require positive scales and 0 < min_area < max_area')
        if not isinstance(self.refinement_passes, int):
            raise ValueError('refinement_passes must be an integer')


class SurfaceGraph:
    """Mesh connectivity, physical edge lengths, and barycentric vertex areas."""
    def __init__(self, mesh):
        self.v, self.f = np.asarray(mesh.v, float), np.asarray(mesh.f)
        v, f = self.v, self.f
        if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
            raise ValueError('Expected finite (V, 3) vertices')
        if (f.ndim != 2 or f.shape[1] != 3 or not len(f) or
                not np.issubdtype(f.dtype, np.integer) or np.any(f < 0) or np.any(f >= len(v))):
            raise ValueError('Expected valid triangular faces')
        triangles = v[f]
        self.face_area = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0],
                                                triangles[:, 2]-triangles[:, 0]), axis=1)/2
        if np.any(self.face_area <= 0):
            raise ValueError('Degenerate mesh faces')
        self.area = np.bincount(f.ravel(), weights=np.repeat(self.face_area/3, 3), minlength=len(v))
        if np.any(self.area <= 0):
            raise ValueError('Isolated mesh vertices')
        face_edges = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]], axis=2)
        self.edges, inverse, counts = np.unique(face_edges.reshape(-1, 2), axis=0,
                                                return_inverse=True, return_counts=True)
        if np.any(counts > 2):
            raise ValueError('Nonmanifold mesh edges are unsupported')
        self.boundary_vertices = np.zeros(len(v), bool)
        self.boundary_vertices[self.edges[counts == 1].ravel()] = True
        self.face_edges = inverse.reshape(-1, 3)
        self.midpoints = v[self.edges].mean(axis=1)
        self.centres = triangles.mean(axis=1)
        self.length = np.linalg.norm(v[self.edges[:, 0]]-v[self.edges[:, 1]], axis=1)
        self.dual_length = np.bincount(inverse, weights=np.linalg.norm(
            self.centres[:, None]-self.midpoints[self.face_edges], axis=2).ravel(), minlength=len(self.edges))
        a, b = self.edges.T
        self.graph = coo_matrix((np.r_[self.length, self.length], (np.r_[a,b], np.r_[b,a])),
                                 shape=(len(v), len(v))).tocsr()
        adjacency = self.graph.copy(); adjacency.data[:] = 1/np.sqrt(3)
        self.laplacian = diags(np.asarray(adjacency.sum(axis=1)).ravel())-adjacency
        self.neighbors = [self.graph.indices[self.graph.indptr[i]:self.graph.indptr[i+1]] for i in range(len(v))]
        self.incident_edges = [[] for _ in v]
        for k, (a, b) in enumerate(self.edges):
            self.incident_edges[a].append(k); self.incident_edges[b].append(k)
        # Link graph around each vertex: used to forbid connectivity-changing moves.
        self.links = [[] for _ in v]
        for a,b,c in f:
            self.links[a].append((b,c)); self.links[b].append((a,c)); self.links[c].append((a,b))

    def smooth(self, values, scale):
        """Mass-weighted implicit graph diffusion, with normalized missing support.

        This is a physical-scale Helmholtz smoother, not an exact Gaussian.
        Missing vertices remain missing in the returned field.
        """
        x = np.asarray(values, float)
        valid = np.isfinite(x)
        if x.shape != (len(self.v),):
            raise ValueError('Expected one scalar per vertex')
        if not valid.any():
            return np.full_like(x, np.nan)
        matrix = diags(self.area) + .5*scale**2*self.laplacian
        preconditioner = diags(1/matrix.diagonal())
        def solve(rhs):
            answer, info = cg(matrix, rhs, M=preconditioner, rtol=1e-7, atol=0., maxiter=1500)
            if info != 0:
                raise RuntimeError(f'Surface smoothing failed to converge ({info})')
            return answer
        numerator = solve(self.area*np.nan_to_num(x, nan=0.))
        denominator = solve(self.area*valid) if not valid.all() else np.ones(len(x))
        result = numerator/np.maximum(denominator, 1e-12)
        result[~valid] = np.nan
        return result


def membrane_evidence(surface, original, processed, background, local_high, local_median, gain, parameters):
    """Continuous local excess plus independent pre-gain contrast/noise diagnostics."""
    arrays = [np.asarray(a, float) for a in (original, processed, background, local_high, local_median, gain)]
    if any(a.shape != (len(surface.v),) or np.isinf(a).any() for a in arrays):
        raise ValueError('Input fields must match the mesh and contain finite values or NaN')
    raw, processed, low, high, median, gain = arrays
    valid = np.logical_and.reduce([np.isfinite(a) for a in arrays]) & (gain > 0) & (high >= low)
    span = np.maximum(high-low, 0.)
    # Undo only the local contrast scale, retaining the continuous enhanced input.
    normalized = np.full(len(raw), np.nan)
    np.divide(np.maximum(processed-low, 0), span*gain, out=normalized, where=valid & (span > 0))
    normalized[valid & (span == 0)] = 0.
    normalized = np.clip(normalized, 0, 2)
    smoothed = surface.smooth(normalized, parameters.smoothing_um)
    raw_smooth = surface.smooth(raw, parameters.smoothing_um)
    residual = np.abs(raw-raw_smooth)
    # Estimate noise from dim interiors so sharp, genuine membranes do not
    # inflate their own noise floor. With insufficient interior support, use
    # the conservative all-sample residual estimate instead.
    interior = valid & (normalized < .25)
    interior_weight = surface.smooth(np.where(valid, interior.astype(float), np.nan), 2.)
    interior_residual = surface.smooth(np.where(valid, np.where(interior, residual, 0.), np.nan), 2.)
    all_residual = surface.smooth(residual, 2.)
    noise = 1.4826*np.where(interior_weight >= .05,
        interior_residual/np.maximum(interior_weight, 1e-12), all_residual)
    snr = span/np.maximum(noise, np.maximum(np.abs(median), 1.)*1e-6)
    relative = span/np.maximum(np.abs(median), 1.)
    quality = np.clip((snr-3.)/5., 0, 1)*np.clip((relative-.10)/.40, 0, 1)
    quality[~valid] = 0.
    return dict(normalized_excess=normalized, smoothed=smoothed,
                evidence=np.clip(smoothed, 0, 1), noise=noise, contrast_to_noise=snr,
                relative_contrast=relative, quality=quality, valid=valid)


def persistent_minima(surface, values, *, prominence, spacing_um, max_evidence):
    """Lower-star merge-tree minima, then intrinsic nonmaximum suppression.

    A minimum's persistence is the flood height at which its basin reaches a
    deeper basin, minus its birth height. Flat plateaus yield one stable seed.
    """
    x = np.asarray(values)
    parent = np.full(len(x), -1, int)
    persistence = np.zeros(len(x))
    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for u in np.flatnonzero(np.isfinite(x))[np.argsort(x[np.isfinite(x)], kind='stable')]:
        parent[u] = u
        for v in surface.neighbors[u]:
            if parent[v] < 0:
                continue
            a, b = root(u), root(v)
            if a == b:
                continue
            if (x[a], a) > (x[b], b):
                a,b = b,a
            persistence[b] = max(0., x[u]-x[b]); parent[b] = a
    for u in np.flatnonzero(parent == np.arange(len(x))):
        persistence[u] = np.inf
    candidates = np.flatnonzero((persistence >= prominence) & (x <= max_evidence))
    candidates = candidates[np.lexsort((candidates, x[candidates], -persistence[candidates]))]
    excluded = np.zeros(len(x), bool); seeds = []
    for u in candidates:
        if excluded[u]:
            continue
        seeds.append(u)
        distance = dijkstra(surface.graph, indices=int(u), limit=spacing_um, directed=False)
        excluded |= distance < spacing_um
    return np.asarray(seeds, int), persistence


def watershed(surface, evidence, seeds):
    """Seeded minimax flood with path length as deterministic plateau tie-break."""
    x = np.asarray(evidence)
    labels = np.full(len(x), -1, int); height = np.full(len(x), np.inf); distance = height.copy()
    queue = []
    for k,u in enumerate(seeds):
        height[u], distance[u], labels[u] = x[u], 0., k
        heapq.heappush(queue, (x[u], 0., int(u), k))
    fixed = np.zeros(len(x), bool); fixed[seeds] = True
    while queue:
        h,d,u,k = heapq.heappop(queue)
        if h != height[u] or d != distance[u] or k != labels[u]:
            continue
        for e in surface.incident_edges[u]:
            a,b = surface.edges[e]; v = b if a == u else a
            if fixed[v] or not np.isfinite(x[v]):
                continue
            hn, dn = max(h,x[v]), d+surface.length[e]
            if (hn,dn) < (height[v],distance[v]):
                height[v],distance[v],labels[v] = hn,dn,k
                heapq.heappush(queue,(hn,dn,int(v),k))
    return labels


def merge_basins(surface, labels, evidence, parameters):
    """Conservative weak-interface merging with a maximum combined surface area."""
    result = labels.copy(); n = int(labels.max())+1
    if not n:
        return result, []
    parent = np.arange(n); areas = np.bincount(labels[labels >= 0], weights=surface.area[labels >= 0], minlength=n)
    a,b = surface.edges.T
    boundary = (labels[a] >= 0) & (labels[b] >= 0) & (labels[a] != labels[b])
    pairs, inverse = np.unique(np.sort(labels[surface.edges[boundary]], axis=1), axis=0, return_inverse=True)
    lengths = surface.dual_length[boundary]
    means = np.bincount(inverse, weights=lengths*np.nanmean(evidence[surface.edges[boundary]], axis=1))/np.bincount(inverse, weights=lengths)
    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]; k = parent[k]
        return k
    log = []
    for i in np.argsort(means):
        a,b = (root(k) for k in pairs[i])
        # Original interfaces are assessed once; this intentionally avoids aggressive cascades.
        if a == b or means[i] >= parameters.merge_below or areas[a]+areas[b] > parameters.max_area_um2:
            continue
        parent[b] = a; areas[a] += areas[b]
        log.append(dict(basin_a=int(a), basin_b=int(b), boundary_evidence=float(means[i])))
    roots = np.array([root(k) for k in range(n)])
    _, compact = np.unique(roots, return_inverse=True)
    result[result >= 0] = compact[result[result >= 0]]
    return result, log


def _connected_link(surface, u, labels, label):
    members = {int(v) for v in surface.neighbors[u] if labels[v] == label}
    if not members:
        return False
    stack = [members.pop()]
    while stack:
        v = stack.pop()
        for a,b in surface.links[u]:
            w = b if a == v else a if b == v else -1
            if w in members:
                members.remove(w); stack.append(w)
    return not members


def refine_partition(surface, labels, evidence, parameters, *, movable=None, protected=(), passes=None, shape_priors=True):
    """Topology-preserving coordinate descent of a shared boundary network.

    Minimise membrane-weighted dual perimeter, weak 5–7-neighbour and broad
    area penalties. Local moves shorten unsupported detours while retaining
    connected regions. This is a mesh-resolution polygon approximation, not a
    continuous/global optimum or a complete search over network topologies.
    """
    labels = labels.copy(); n = int(labels.max())+1
    if n == 0:
        return labels, []
    allowed = np.ones(len(labels), bool) if movable is None else np.asarray(movable, bool).copy()
    allowed[np.asarray(protected, int)] = False
    a,b = surface.edges.T
    score = np.nan_to_num(evidence, nan=0.)
    weights = surface.dual_length*(parameters.length_penalty+(1-score[surface.edges].mean(axis=1))**2)
    area = np.bincount(labels[labels >= 0], weights=surface.area[labels >= 0], minlength=n)
    compact = shape_priors and parameters.shape_index_penalty>0
    if compact:
        cut = labels[surface.edges[:,0]]!=labels[surface.edges[:,1]]
        ends = labels[surface.edges[cut]].ravel()
        perimeter = np.bincount(ends[ends>=0], weights=np.repeat(surface.dual_length[cut],2)[ends>=0],
                                minlength=n)
    def compactness(length, size):
        return parameters.shape_index_penalty*max(length/np.sqrt(max(size,1.e-9))-3.8,0.)**2
    contacts = {}
    def pair(a,b):
        return (min(a,b), max(a,b))
    for a,b in labels[surface.edges]:
        if a >= 0 and b >= 0 and a != b:
            key=pair(a,b); contacts[key]=contacts.get(key,0)+1
    degree = np.zeros(n, int)
    for a,b in contacts:
        degree[a]+=1; degree[b]+=1
    def side_cost(d):
        return max(5-d, 0)**2 + max(d-7, 0)**2
    def area_cost(x):
        return max(parameters.min_area_um2/max(x, 1e-9)-1, 0)**2 + max(x/parameters.max_area_um2-1, 0)**2
    def energy():
        active = (labels[surface.edges[:,0]] >= 0) & (labels[surface.edges[:,1]] >= 0)
        e = float(weights[active & (labels[surface.edges[:,0]] != labels[surface.edges[:,1]])].sum())
        if shape_priors:
            e += parameters.side_penalty*sum(side_cost(d) for d in degree[area > 0])
            e += parameters.area_penalty*sum(area_cost(s) for s in area[area > 0])
            if compact:
                e += sum(compactness(l,s) for l,s in zip(perimeter,area) if s>0)
        return e
    history = [dict(pass_index=0, moves=0, energy=energy())]
    for iteration in range(parameters.refinement_passes if passes is None else passes):
        boundary = surface.edges[(labels[surface.edges[:,0]] != labels[surface.edges[:,1]])].ravel()
        candidates = np.unique(boundary)
        # Alternate traversal direction to reduce index-order bias.
        if iteration % 2:
            candidates = candidates[::-1]
        moves = 0
        for u in candidates:
            old = labels[u]
            if not allowed[u] or old < 0 or not _connected_link(surface,u,labels,old):
                continue
            neighbors = surface.neighbors[u]; neighborhood = labels[neighbors]
            if np.any(neighborhood < 0):
                continue
            eids = surface.incident_edges[u]
            best, best_delta, best_changes = old, -1e-10, None
            if compact:
                lengths=surface.dual_length[eids]
                other_labels=labels[np.where(surface.edges[eids,0]==u,surface.edges[eids,1],surface.edges[eids,0])]
                # Only the losing and gaining cells change perimeter.
                old_change=2*lengths[other_labels==old].sum()-lengths.sum()
            for new in np.unique(neighborhood):
                if new == old or not _connected_link(surface,u,labels,new):
                    continue
                changes = {}; delta = 0.
                for e in eids:
                    a,b = surface.edges[e]; v = b if a == u else a; other = labels[v]
                    delta += weights[e]*(int(new != other)-int(old != other))
                    if old != other:
                        key=pair(old,other); changes[key]=changes.get(key,0)-1
                    if new != other:
                        key=pair(new,other); changes[key]=changes.get(key,0)+1
                degrees = {}
                for (a,b), change in changes.items():
                    before = contacts.get((a,b),0)
                    change_degree = int(before+change > 0)-int(before > 0)
                    degrees[a]=degrees.get(a,0)+change_degree; degrees[b]=degrees.get(b,0)+change_degree
                if shape_priors:
                    delta += parameters.side_penalty*sum(side_cost(degree[k]+d)-side_cost(degree[k]) for k,d in degrees.items())
                    s=surface.area[u]
                    delta += parameters.area_penalty*(area_cost(area[old]-s)+area_cost(area[new]+s)-area_cost(area[old])-area_cost(area[new]))
                    if compact:
                        new_change=lengths.sum()-2*lengths[other_labels==new].sum()
                        delta += (compactness(perimeter[old]+old_change,area[old]-s)
                                  +compactness(perimeter[new]+new_change,area[new]+s)
                                  -compactness(perimeter[old],area[old])-compactness(perimeter[new],area[new]))
                if delta < best_delta:
                    best,best_delta,best_changes = new,delta,(changes,degrees)
                    if compact: best_change=new_change
            if best != old:
                changes,degrees = best_changes
                for key,change in changes.items():
                    contacts[key]=contacts.get(key,0)+change
                for k,d in degrees.items():
                    degree[k]+=d
                area[old]-=surface.area[u]; area[best]+=surface.area[u]
                if compact:
                    perimeter[old]+=old_change
                    perimeter[best]+=best_change
                labels[u]=best; moves+=1
        history.append(dict(pass_index=iteration+1, moves=moves, energy=energy()))
        if not moves:
            break
    return labels, history


def boundary_network(surface, labels, evidence=None, quality=None, support_threshold=.4):
    """Extract exact shared barycentric boundaries, junctions and ordered sides.

    Cell area is the sum of its vertex wedges, exactly face_area/3 per incident
    vertex. Adjacency requires a positive-length shared boundary, not a corner.
    """
    f,edges = surface.f,surface.edges
    fe = surface.face_edges
    different = (labels[edges[:,0]] != labels[edges[:,1]]) & np.all(labels[edges] >= 0, axis=1)
    face_id, local_edge = np.where(different[fe])
    edge_id = fe[face_id,local_edge]
    pairs = np.sort(labels[edges[edge_id]], axis=1)
    xyz = np.stack([surface.midpoints[edge_id],surface.centres[face_id]], axis=1)
    length = np.linalg.norm(xyz[:,1]-xyz[:,0],axis=1)
    nodes = np.column_stack([edge_id, len(edges)+face_id])
    if evidence is None:
        score = np.ones(len(face_id)); q = score.copy()
    else:
        # All three face values contribute to the segment midpoint interpolation.
        e = np.nan_to_num(evidence, nan=0.)
        score = .5*(e[edges[edge_id]].mean(axis=1)+e[f[face_id]].mean(axis=1))
        qfield = np.ones(len(labels)) if quality is None else np.nan_to_num(quality, nan=0.)
        q = .5*(qfield[edges[edge_id]].mean(axis=1)+qfield[f[face_id]].mean(axis=1))
    supported = score >= support_threshold
    groups = {}
    for i,p in enumerate(pairs):
        groups.setdefault(tuple(p),[]).append(i)
    rows = []
    for pair, ids in groups.items():
        by_node = {}
        for i in ids:
            for node in nodes[i]: by_node.setdefault(node,[]).append(i)
        unused = set(ids)
        while unused:
            endpoints = [u for u,ii in by_node.items() if sum(i in unused for i in ii)==1]
            start = min(endpoints) if endpoints else int(nodes[min(unused),0])
            node=start; ordered=[]
            while True:
                options=[i for i in by_node[node] if i in unused]
                if not options: break
                i=min(options); unused.remove(i); ordered.append(i)
                node=int(nodes[i,1] if nodes[i,0]==node else nodes[i,0])
            closed = node == start
            gap=max_gap=0.
            traversal = ordered+ordered if closed else ordered
            for i in traversal:
                gap=0. if supported[i] else gap+length[i]
                max_gap=max(max_gap,gap)
            ll=length[ordered].sum(); max_gap=min(max_gap,ll)
            rows.append(dict(patch_a=int(pair[0]),patch_b=int(pair[1]),length_um=float(ll),
                support_fraction=float(np.average(supported[ordered],weights=length[ordered])),
                mean_evidence=float(np.average(score[ordered],weights=length[ordered])),
                quality=float(np.average(q[ordered],weights=length[ordered])),
                max_gap_um=float(max_gap), closed=closed))
    columns=['patch_a','patch_b','length_um','support_fraction','mean_evidence','quality','max_gap_um','closed']
    table = pd.DataFrame(rows,columns=columns)
    fl = labels[f]
    corners = (fl[:,0] != fl[:,1]) & (fl[:,1] != fl[:,2]) & (fl[:,0] != fl[:,2]) & np.all(fl >= 0,axis=1)
    return dict(segments=xyz,pairs=pairs,length=length,score=score,quality=q,supported=supported,
                corners=surface.centres[corners],corner_labels=fl[corners],edges=table)


def patch_confidence(surface, labels, network, valid, parameters):
    """Heuristic evidence scores, explicit rejection reasons, and surface areas."""
    table=network['edges']; rows=[]
    unassigned_neighbor=np.zeros(len(labels),bool)
    a,b=surface.edges.T
    unassigned_neighbor[a[labels[b] < 0]]=True; unassigned_neighbor[b[labels[a] < 0]]=True
    for k in np.unique(labels[labels >= 0]):
        vertices=labels==k; area=float(surface.area[vertices].sum())
        edges=table[(table.patch_a==k)|(table.patch_b==k)]
        neighbors=set(edges.patch_a)|set(edges.patch_b); neighbors.discard(k)
        perimeter=float(edges.length_um.sum())
        support=float(np.average(edges.support_fraction,weights=edges.length_um)) if perimeter else 0.
        quality=float(np.average(edges.quality,weights=edges.length_um)) if perimeter else 0.
        gap=float(edges.max_gap_um.max()) if perimeter else float('inf')
        coverage=float(np.average(valid[vertices],weights=surface.area[vertices]))
        open_boundary=bool((unassigned_neighbor | surface.boundary_vertices)[vertices].any())
        gap_score=np.exp(-gap/max(parameters.max_gap_um,1e-9))
        confidence=(.55*support+.25*quality+.20*gap_score)*coverage
        reasons=[]
        if not perimeter: reasons.append('no boundary')
        if area < parameters.min_area_um2 or area > parameters.max_area_um2: reasons.append('area')
        if support < parameters.min_boundary_support: reasons.append('boundary support')
        if gap > parameters.max_gap_um: reasons.append('long gap')
        if quality < parameters.min_raw_quality: reasons.append('raw signal quality')
        if open_boundary or coverage < .95: reasons.append('missing support')
        if confidence < parameters.confidence_threshold: reasons.append('confidence')
        rows.append(dict(patch_id=int(k),area_um2=area,neighbors=len(neighbors),perimeter_um=perimeter,
                         boundary_support=support,raw_quality=quality,max_gap_um=gap,confidence=confidence,
                         accepted=not reasons,rejection='; '.join(reasons)))
    return pd.DataFrame(rows,columns=['patch_id','area_um2','neighbors','perimeter_um','boundary_support',
                        'raw_quality','max_gap_um','confidence','accepted','rejection'])


def partition_components(surface, labels):
    """Unique connected patch IDs and original-label mapping (no cell assignment)."""
    edges=surface.edges; selected=(labels[edges[:,0]]==labels[edges[:,1]])
    a,b=edges[selected].T
    graph=coo_matrix((np.ones(2*len(a)),(np.r_[a,b],np.r_[b,a])),shape=surface.graph.shape).tocsr()
    _, components=connected_components(graph,directed=False)
    _, first=np.unique(components,return_index=True)
    return components, labels[first]


def hybrid_partition(surface, fitted, patch_table, baseline, evidence, parameters):
    """Whole-patch acceptance, conservative sliver rejection, and local seam fitting.

    Baseline label identities are preserved in origin_labels; final patch IDs
    describe connected geometry only. A clipped/split baseline territory does
    NOT assign its nucleus to a Bcat patch. Outside the seam band, fallback
    geometry is unchanged. No accepted Bcat yields the exact baseline labels.
    """
    baseline=np.asarray(baseline)
    if baseline.shape != fitted.shape or not np.issubdtype(baseline.dtype,np.integer) or np.any(baseline < 0):
        raise ValueError('Fallback must cover every vertex with a nonnegative integer label')
    accepted=set(patch_table.loc[patch_table.accepted,'patch_id'].astype(int))
    offset=int(baseline.max())+1
    sliver_rejected=set()
    absorbed=np.zeros(len(baseline),bool)
    while True:
        use=np.isin(fitted,list(accepted))
        hybrid=np.where(use,offset+fitted,baseline)
        components,origins=partition_components(surface,hybrid)
        sizes=np.bincount(components,weights=surface.area)
        # Only inspect fallback pieces that have actually been clipped by a Bcat patch.
        baseline_area=np.bincount(baseline,weights=surface.area)
        clipped=np.bincount(baseline[use],minlength=offset)>0
        bad_ids=np.flatnonzero((origins < offset) & (sizes < parameters.min_area_um2))
        bad_ids=[k for k in bad_ids if clipped[origins[k]] and baseline_area[origins[k]] >= parameters.min_area_um2]
        if not bad_ids: break
        # Narrow residual strips are part of the transition, not new cells.
        # Absorb only whole small components reachable from accepted Bcat within
        # the physical transition width, without crossing retained fallback.
        bad=np.isin(components,bad_ids)
        traversable=use | bad
        a,b=surface.edges.T
        take=traversable[a] & traversable[b]
        graph=coo_matrix((np.r_[surface.length[take],surface.length[take]],
            (np.r_[a[take],b[take]],np.r_[b[take],a[take]])),shape=surface.graph.shape).tocsr()
        distance,_,nearest=dijkstra(graph,indices=np.flatnonzero(use),min_only=True,
            return_predecessors=True,limit=parameters.transition_um,directed=False)
        absorb_ids=[k for k in bad_ids if np.all(distance[components==k] <= parameters.transition_um)]
        absorbed=np.isin(components,absorb_ids)
        hybrid[absorbed]=offset+fitted[nearest[absorbed]]
        bad &= ~absorbed
        if not bad.any(): break
        adjacent=surface.edges[np.any(bad[surface.edges],axis=1)].ravel()
        reject=set(fitted[adjacent]) & accepted
        if not reject: break
        accepted-=reject; sliver_rejected |= reject
    if not accepted:
        return dict(labels=baseline.copy(),origin_labels=baseline.copy(),provenance=np.zeros(len(baseline),int),
                    transition=np.zeros(len(baseline),bool),accepted_patches=np.array([],int),
                    sliver_rejected=np.array(sorted(sliver_rejected),int),history=[])
    use=hybrid >= offset
    seam_edges=surface.edges[use[surface.edges[:,0]] != use[surface.edges[:,1]]]
    transition=np.zeros(len(baseline),bool)
    if len(seam_edges) and parameters.transition_um > 0:
        distance=dijkstra(surface.graph,indices=np.unique(seam_edges),min_only=True,
                          limit=parameters.transition_um,directed=False)
        transition=(distance <= parameters.transition_um) | absorbed
        hybrid,history=refine_partition(surface,hybrid,evidence,parameters,movable=transition,
                                        passes=2,shape_priors=False)
    else:
        history=[]
    final,_=partition_components(surface,hybrid)
    provenance=np.where(hybrid >= offset,1,0); provenance[transition]=2
    return dict(labels=final,origin_labels=hybrid,provenance=provenance,transition=transition,
                accepted_patches=np.array(sorted(accepted),int),sliver_rejected=np.array(sorted(sliver_rejected),int),
                history=history)


def initialize_bcat_surface(mesh, fields, parameters=None):
    """Membrane-only initializer; no nucleus or Voronoi inputs are required."""
    parameters=parameters or FitParameters(); surface=SurfaceGraph(mesh)
    evidence=membrane_evidence(surface, fields['original_mean'],fields['equalized'],fields['local_low'],
        fields['local_high'],fields['local_median'],fields['gain'],parameters)
    flood=evidence['smoothed'].copy()
    # Flat/noisy areas cannot supply automatic seeds. Watershed may still reach
    # them; confidence rejection, rather than a binary mask, controls acceptance.
    seeds,persistence=persistent_minima(surface,flood,prominence=parameters.seed_prominence,
        spacing_um=parameters.seed_spacing_um,max_evidence=parameters.seed_max_evidence)
    seeds=seeds[evidence['quality'][seeds] >= parameters.min_raw_quality]
    initial=watershed(surface,flood,seeds)
    merged,merge_log=merge_basins(surface,initial,evidence['evidence'],parameters)
    protected=[]
    for k in np.unique(merged[seeds]):
        s=seeds[merged[seeds]==k]; protected.append(s[np.argmin(flood[s])])
    fitted,history=refine_partition(surface,merged,evidence['evidence'],parameters,protected=protected)
    network=boundary_network(surface,fitted,evidence['evidence'],evidence['quality'],parameters.support_threshold)
    patches=patch_confidence(surface,fitted,network,evidence['valid'],parameters)
    return dict(surface=surface,parameters=asdict(parameters),evidence=evidence,seeds=seeds,persistence=persistence,
                watershed=initial,merged=merged,fitted=fitted,merge_log=merge_log,refinement=history,
                network=network,patches=patches)


def fit_bcat_surface(mesh, fields, baseline_labels, parameters=None):
    """Legacy hybrid workflow; polygon development uses the membrane-only API."""
    result=initialize_bcat_surface(mesh, fields, parameters)
    parameters=parameters or FitParameters()
    surface,evidence,patches=result['surface'],result['evidence'],result['patches']
    hybrid=hybrid_partition(surface,result['fitted'],patches,baseline_labels,evidence['evidence'],parameters)
    patches['used_in_hybrid']=patches.patch_id.isin(hybrid['accepted_patches'])
    patches['hybrid_rejection']=np.where(patches.patch_id.isin(hybrid['sliver_rejected']), 'fallback interface/sliver', patches.rejection)
    result.update(baseline=np.asarray(baseline_labels).copy(),hybrid=hybrid,
        hybrid_network=boundary_network(surface,hybrid['labels'],evidence['evidence'],evidence['quality'],parameters.support_threshold))
    return result


def subdivided_voronoi_fallback(original_mesh, target_mesh, projected_original_ids):
    """Existing graph-pipeline Voronoi, lifted to its midpoint-subdivided mesh.

    Original vertices retain their exact owners. At an added edge midpoint,
    interpolate the endpoint geodesic distance functions and select the smaller
    value. This supports the one-step midpoint subdivision used in the Bcat
    cache, and fails explicitly for an unrelated mesh. No nuclei are reprojected.
    """
    from scipy.spatial import cKDTree
    from organograph.projection.voronoi import voronoi_on_mesh_dijkstra
    owner,distance=voronoi_on_mesh_dijkstra(original_mesh,projected_original_ids)
    if np.any(owner < 0):
        raise ValueError('Original Voronoi does not cover every mesh component')
    f=np.asarray(original_mesh.f); v=np.asarray(original_mesh.v, dtype=float)
    edges=np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
    midpoint=v[edges].mean(axis=1)
    a,b=edges.T
    first=(distance[a] < distance[b]) | ((distance[a] == distance[b]) & (owner[a] <= owner[b]))
    midpoint_owner=np.where(first,owner[a],owner[b])
    error,indices=cKDTree(np.concatenate([v,midpoint])).query(target_mesh.v)
    if np.any(error > 1e-7):
        raise ValueError('Bcat mesh is not the expected midpoint subdivision of the graph mesh')
    return np.r_[owner,midpoint_owner][indices],dict(original_vertices=len(v),
        original_owner=owner,max_mapping_error_um=float(error.max()),
        method='original_mesh_dijkstra_with_endpoint_distance_midpoint_lift')


def save_fit_artifacts(result, stem, *, metadata):
    """Save all numerical stages and connected-patch provenance, without pickle."""
    import json
    from pathlib import Path
    stem=Path(stem); stem.parent.mkdir(parents=True,exist_ok=True)
    arrays={k:result[k] for k in ('seeds','persistence','watershed','merged','fitted','baseline')}
    arrays.update(vertices=result['surface'].v,faces=result['surface'].f)
    arrays.update({'evidence_'+k:v for k,v in result['evidence'].items()})
    arrays.update({'hybrid_'+k:result['hybrid'][k] for k in ('labels','origin_labels','provenance','transition','accepted_patches','sliver_rejected')})
    for key in ('network','hybrid_network'):
        arrays.update({key+'_'+k:result[key][k] for k in ('segments','pairs','length','score','quality','supported','corners','corner_labels')})
    arrays['metadata_json']=json.dumps(dict(metadata,parameters=result['parameters']),allow_nan=False)
    np.savez_compressed(stem.with_suffix('.npz'),**arrays)
    result['patches'].to_csv(str(stem)+'_candidate_patches.csv',index=False)
    for key in ('network','hybrid_network'):
        result[key]['edges'].to_csv(str(stem)+'_'+key+'_adjacency.csv',index=False)
    pd.DataFrame(result['refinement']).to_csv(str(stem)+'_refinement.csv',index=False)
    (stem.with_suffix('.json')).write_text(json.dumps(dict(metadata,parameters=result['parameters'],
        merge_log=result['merge_log'],refinement=result['refinement'],transition_refinement=result['hybrid']['history']),indent=2,allow_nan=False))
    labels=result['hybrid']['labels']; origins=result['hybrid']['origin_labels']; offset=int(result['baseline'].max())+1
    rows=[]
    for k in np.unique(labels):
        mask=labels==k; origin=int(origins[np.flatnonzero(mask)[0]])
        rows.append(dict(patch_id=int(k),area_um2=float(result['surface'].area[mask].sum()),
            source='Bcat' if origin >= offset else 'Voronoi',
            source_patch_id=origin-offset if origin >= offset else origin,
            transition_area_um2=float(result['surface'].area[mask & result['hybrid']['transition']].sum())))
    pd.DataFrame(rows).to_csv(str(stem)+'_hybrid_patches.csv',index=False)
