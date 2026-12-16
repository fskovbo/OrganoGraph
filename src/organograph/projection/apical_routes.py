"""Resolve competing apical nucleus routes using 3D Bcat and local surface evidence."""
from dataclasses import dataclass

import igl
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import apical_nuclei as paths, lateral, lateral_quality, membrane_sheets
from .apical_refinement import _resample
from .membrane_tracking import _basis
from ..segmentation.bcat import persistent_minima


@dataclass(frozen=True)
class Parameters:
    search_um: float = 10.
    prominence: float = .09
    coverage: float = .13
    margin: float = .023
    max_peak_increase: float = .32
    max_exposure_increase: float = .023

    def __post_init__(self):
        if (not np.isfinite(list(vars(self).values())).all() or min(vars(self).values()) < 0
                or self.search_um <= 0 or self.prominence <= 0):
            raise ValueError('Check search distance, prominence and route penalties')


def normalize(surface, fields, target):
    """Same local contrast floor used to assess the tracked apical field."""
    low, high = lateral_quality.limits(surface, fields)
    return (fields-low)/np.maximum(.25*target, high-low)


def interiors(s, relative, p):
    """Find persistent dark interiors. No polygon boundaries or cell counts are assumed."""
    image = s.smooth(relative.clip(-.15, 1.3), .40)
    seeds, prominence = persistent_minima(s, image, prominence=p.prominence,
                                         spacing_um=1.65, max_evidence=.48)
    # A deep minimum in a broad featureless area is not sufficient. Look
    # for flanking Bcat in several directions on the same local sheet.
    tree = cKDTree(s.v)
    basis = _basis(s.n[seeds])
    rays = paths.RAYS[::2] @ basis
    xyz = s.v[seeds, None, None] + rays[:, :, None]*np.arange(1.,3.51,.5)[None,:,None]
    dist, j = tree.query(xyz)
    aligned = lateral.dot(s.n[j], s.n[seeds, None, None]) > .45
    peaks = np.where(aligned & (dist < 1.), image[j], np.nan)
    rise = np.max(np.nan_to_num(peaks, nan=-1.), axis=2)-image[seeds,None]
    support = np.clip((rise-.09)/.34, 0., 1.)
    surround = np.minimum(support[:, :6], support[:, 6:]).mean(axis=1)
    confidence = np.clip(prominence[seeds]/.28, .3, 1.)*np.sqrt(surround)
    return dict(seed=seeds, confidence=confidence, surround=surround, image=image)


def distances(s, seeds, endpoints, limit):
    """Distances on the connected mesh prevent shortcuts to opposing walls."""
    nearest = cKDTree(s.v).query(endpoints)[1]
    result = np.empty((len(seeds), len(endpoints)), np.float32)
    for k in range(0, len(seeds), 48):
        rows = seeds[k:k+48]
        result[k:k+len(rows)] = dijkstra(s.graph, indices=rows, limit=limit)[:,nearest]
    return result


def _links(rec, prior, s, openings, p):
    seeds, confidence = openings['seed'], openings['confidence']
    dist = distances(s, seeds, prior['xyz'], p.search_um)
    owner = np.full(len(prior['xyz']), -1, int)
    if not len(seeds):
        return owner, np.empty(0,int), np.empty(0,int), np.empty(0)
    # Endpoints near a dark minimum already provide coverage, including
    # endpoints of routes that cannot safely be changed.
    dist[confidence < .2] = np.inf
    closest = dist.argmin(axis=0)
    near = dist.min(axis=0) <= 2.45
    owner[near] = closest[near]
    target, rows = np.where((dist <= p.search_um) & (confidence[:,None] >= .2)
                            & (np.arange(len(seeds))[:,None] != owner))
    old = prior['length_um'][rows]
    xyz = s.v[seeds[target]]
    direct = xyz-rec['nuclei_xyz'][rows]
    earlier = prior['xyz'][rows]-rec['nuclei_xyz'][rows]
    length = np.linalg.norm(direct, axis=1)
    shift = np.linalg.norm(xyz-prior['xyz'][rows], axis=1)
    ok = ((prior['reason'][rows] == 'hit') & (old > 4.) & (length < old*1.35+1.)
          & (length > .6*old) & (shift <= .68*old) & (shift > 1.)
          & (lateral.dot(lateral.unit(direct),lateral.unit(earlier)) > .76))
    return owner, rows[ok], target[ok], dist[target[ok], rows[ok]]


def _initial(prior, rows, reverse, target, count):
    """Connect the measured nucleus to the opening from both ends of the wall."""
    t = np.linspace(0.,1.,count)
    forward = membrane_sheets._rescale(prior['path'][rows], prior['steps'][rows], t)
    tip = reverse[target, 0]
    start = forward[:,0]
    # Preserve the bend predicted by the original route toward the nucleus.
    forward += t[None,:,None]*(tip-forward[:,-1])[:,None]
    # The first 8 µm from the lumen follow notebook 25's jointly fitted
    # columns. Join to the nuclear end with a taper for larger mismatches.
    distance = np.linalg.norm(tip-start, axis=1)
    depth = distance[:,None]*(1.-t)
    j = np.minimum((2*depth).astype(int), reverse.shape[1]-2)
    a, b = reverse[target[:,None],j], reverse[target[:,None],j+1]
    backward = a+np.clip(2*depth-j,0.,1.)[...,None]*(b-a)
    weight = np.clip(1.-depth/8.,0.,1.)*np.clip(t/.35,0.,1.)
    return forward+(backward-forward)*weight[...,None]


def _relax(volume, initial, field, grid):
    """Minimize transverse Bcat along a smooth path with both endpoints fixed."""
    count = initial.shape[1]
    identity = np.eye(count)
    d, dd = np.diff(identity, axis=0), np.diff(identity,n=2,axis=0)
    # Linear systems act across depths. A dark stretch is constrained by
    # both observable ends, the fitted wall directions and the initial path.
    system = 1.13*identity + 1.35*d.T@d + 12.*dd.T@dd
    solve = np.zeros_like(system)
    solve[1:-1,1:-1] = np.linalg.inv(system[1:-1,1:-1])
    center = .5*(initial[:,1:]+initial[:,:-1])
    direction = lateral.sample(field,center.reshape(-1,3),volume,grid).reshape(center.shape)
    velocity = np.diff(initial,axis=1)
    agreement = np.clip(lateral.dot(direction,lateral.unit(velocity)), 0., 1.)
    delta = lateral.unit(direction)*np.linalg.norm(velocity, axis=2, keepdims=True)-velocity
    prior = 1.35*d.T@(agreement[...,None]*delta) - 12.*dd.T@(dd@initial)
    forward = lateral.unit(initial[:,-1]-initial[:,0])
    axes = _basis(forward)
    offset = np.zeros_like(initial)
    for _ in range(5):
        x = initial+offset
        force = np.zeros_like(x)
        for axis in axes.transpose(1,0,2):
            u = axis[:,None]
            hi = np.log1p(_resample(volume, x+.38*u))
            lo = np.log1p(_resample(volume, x-.38*u))
            force -= np.nan_to_num(hi-lo)[...,None]*u
        force /= np.maximum(1., np.linalg.norm(force,axis=2,keepdims=True)/.36)
        offset = solve @ (offset+force+prior)
        offset -= lateral.dot(offset, forward[:,None])[...,None]*forward[:,None]
        offset /= np.maximum(1., np.linalg.norm(offset,axis=2,keepdims=True)/1.5)
    return initial+offset


def valid_routes(rec, volume, points):
    """Stop at the first apical surface. Allow only the thin label rim at the tip."""
    v,f = rec['vertices'],rec['faces']
    tree = igl.AABB()
    tree.init(v,f)
    edges = np.diff(points,axis=1)
    n = len(points)
    origin = np.ascontiguousarray(points[:,:-1].reshape(-1,3))
    face, t, _ = tree.intersect_ray_first(v, f, origin, edges.reshape(-1,3))
    crossing = ((face >= 0) & (t < 1.-1.e-5)).reshape(n,-1)
    valid = ~crossing.any(axis=1)
    # Check endpoints and midpoints at submicron resolution. Do not ignore
    # a gap near an unrelated opposing wall or permit backward segments.
    direct = lateral.unit(points[:,-1]-points[:,0])
    valid &= (lateral.dot(lateral.unit(edges), direct[:,None]) > .12).all(axis=1)
    for x in (points[:,:-1], points[:,:-1]+.5*edges):
        tissue = lateral.tissue(volume,x.reshape(-1,3)).reshape(n,-1)
        valid &= (tissue | (np.linalg.norm(x-points[:,-1:],axis=2) < 1.25)).all(axis=1)
    return valid


def proposals(rec, volume, prior, surface, openings, columns, direction, grid, p):
    """Cache eligible paths, keeping nucleus and site identity independent of scoring."""
    owner, rows, target, distance = _links(rec, prior, surface, openings, p)
    # Use the exact point on the original triangulation. Stored trajectories
    # are single precision, which can move the endpoint past the triangle.
    reverse = columns[openings['seed']].astype(float)
    reverse[:,0] = surface.v[openings['seed']]
    if not len(rows):
        return dict(owner=owner, rows=rows, target=target, distance=distance,
                    path=np.empty((0,41,3)), face=np.empty(0,int), wall=np.empty((0,3)), tested=0)
    err, face, closest = igl.point_mesh_squared_distance(reverse[:,0],rec['vertices'],rec['faces'])
    np.testing.assert_allclose(err, 0., atol=1.e-10)
    reverse[:,0] = closest
    pieces, costs, selected = [], [], []
    count = 41
    for start in range(0,len(rows),512):
        sl = slice(start,start+512)
        x = _initial(prior,rows[sl],reverse,target[sl],count)
        x = _relax(volume,x,direction,grid)
        valid = valid_routes(rec,volume,x)
        if valid.any():
            pieces.append(x[valid])
            selected.append(start+np.flatnonzero(valid))
            costs.append(paths.wall_exposure(volume,x[valid]))
    if pieces:
        keep = np.concatenate(selected)
        points = np.concatenate(pieces)
        wall = np.concatenate(costs)
    else:
        keep = np.empty(0,int)
        points = np.empty((0,count,3))
        wall = np.empty((0,3))
    return dict(owner=owner, rows=rows[keep], target=target[keep], distance=distance[keep],
                path=points, face=face[target[keep]], wall=wall, tested=len(rows))


def allocate(owner, confidence, rows, target, cost, reward):
    """Select joint chains with a free option to keep every original route.

    One column per interior accounts for coverage only once. A previously
    occupied column gets a larger credit than any new one. As every move
    has a positive cost, a unique occupant can leave only with a replacement.
    Other nuclei can keep their exact positions in individual reserve columns.
    """
    n, m = len(owner), len(confidence)
    if np.any(cost < 0):
        raise ValueError('Route changes require nonnegative costs')
    counts = np.bincount(owner[owner >= 0], minlength=m)
    credit = np.where(counts > 0, reward+.01, reward*confidence)
    matrix = np.full((n,m+n), np.inf)
    i = np.arange(n)
    matrix[i,m+i] = 0.
    seated = owner >= 0
    matrix[i[seated],owner[seated]] = -credit[owner[seated]]
    matrix[rows,target] = cost-credit[target]
    chosen = np.full(n,-1,int)
    _, col = linear_sum_assignment(matrix)
    use = (col[rows] == target) & (owner[rows] != target)
    chosen[rows[use]] = np.flatnonzero(use)
    return chosen


def match(prior, bank, endpoint, p):
    """Trade measured path quality and displacement against interior evidence."""
    rows, target, owner = (bank[k] for k in ('rows','target','owner'))
    wall = np.column_stack([prior[k] for k in ('exposure','peak','integral')])
    change = bank['wall']-wall[rows]
    delta = change @ [.65,.10,.03]
    gain = endpoint[rows]-bank['image'][bank['seed'][target]]
    gap = prior['gap_um'][rows]
    length = prior['length_um'][rows]
    dist = bank['distance']
    strain = dist/length.clip(5.)
    # An unclaimed endpoint in an already sparse area may represent a
    # missing outline. Avoid shifting the vacancy from one cell to another.
    crowded = np.clip((2.8-gap)/1.5, 0., 1.)
    cost = (p.margin + .0013*dist**2 + .09*strain**2 + delta
            - .05*np.clip(gain,-.5,.7) - .026*crowded)
    cost += .045*(owner[rows] < 0)*(1.-crowded)
    ok = ((change[:,0] <= p.max_exposure_increase) & (change[:,1] <= p.max_peak_increase)
          & (bank['wall'][:,1] <= np.maximum(1.,wall[rows,1]))
          & (bank['wall'][:,0] <= np.maximum(.048,wall[rows,0]))
          & ((owner[rows] >= 0) | (gap < 2.6) | ((gain > .22) & (delta < 0.)))
          & np.isfinite(cost))
    eligible = np.where(ok, np.maximum(cost,.006+.0006*dist**2), np.inf)
    choice = allocate(owner,bank['confidence'],rows,target,eligible,p.coverage)
    return choice, eligible


def _trial(prior, bank, choice):
    xyz = prior['xyz'].copy()
    moving = choice >= 0
    xyz[moving] = bank['path'][choice[moving],-1]
    return xyz


def _conflicts(prior, bank, choice):
    """Check moving paths against all paths, including other simultaneous changes."""
    moving = np.flatnonzero(choice >= 0)
    paths_new = bank['path'][choice[moving]]
    extra = max(0,paths_new.shape[1]-prior['path'].shape[1])
    data = np.pad(prior['path'],((0,0),(0,extra),(0,0)),constant_values=np.nan)
    data[moving] = np.nan
    data[moving,:paths_new.shape[1]] = paths_new
    sites = np.concatenate((data, .5*(data[:,1:]+data[:,:-1])), axis=1)
    i,j = np.where(np.isfinite(sites[...,0]))
    check = choice[i] >= 0
    pairs = cKDTree(sites[i[check],j[check]]).sparse_distance_matrix(
        cKDTree(sites[i,j]), .8, output_type='coo_matrix')
    source, other = i[check][pairs.row], i[pairs.col]
    return np.unique(source[source != other])


def guard(s, prior, bank, cost, p):
    """Remove departures that open a new hole and solve the entire matching again."""
    tree = cKDTree(s.v)
    old = tree.query(prior['xyz'])[1]
    before, _, source = dijkstra(s.graph, indices=np.unique(old), min_only=True,
                                 return_predecessors=True)
    penalty = cost.copy()
    rows, target = bank['rows'], bank['target']
    while True:
        choice = allocate(bank['owner'],bank['confidence'],rows,target,penalty,p.coverage)
        changed = choice >= 0
        if not changed.any():
            return choice
        xyz = _trial(prior,bank,choice)
        after = dijkstra(s.graph, indices=tree.query(xyz)[1], min_only=True)
        lost = (before <= 4.) & (after > 4.)
        area = np.bincount(source[lost], weights=s.area[lost], minlength=len(s.v))
        # A chain can supply a replacement near the old endpoint. Measure
        # actual loss after applying all moves, not the old gap in isolation.
        # A dark starting point may itself belong to a small, unrecognized
        # cell. Preserve that interior unless another route still covers it.
        dark = (bank['image'][old] < .30) & (prior['gap_um'] > 2.1)
        leave = changed & ((area[old] > 2.5) | (after[old] > 3.2)
                           | (dark & (after[old] > 2.35)))
        tight = changed & (cKDTree(xyz).query(xyz,k=2)[0][:,1] < 1.65)
        tight[_conflicts(prior,bank,choice)] = True
        if not (leave | tight).any():
            return choice
        penalty[leave[rows]] = np.inf
        penalty[choice[tight]] = np.inf


def result(prior, bank, choice):
    """Keep the original nucleus order and every unchanged path, including failures."""
    moved = choice >= 0
    idx = choice[moved]
    xyz = _trial(prior,bank,choice)
    route = {k:prior[k].copy() for k in ('steps','face','reason','neck','exposure','peak','integral')}
    count = bank['path'].shape[1]
    path = prior['path'].copy()
    if moved.any():
        extra = max(0,count-path.shape[1])
        path = np.pad(path, ((0,0),(0,extra),(0,0)),constant_values=np.nan)
        path[moved] = np.nan
        path[moved,:count] = bank['path'][idx]
    route['steps'][moved] = count-1
    route['face'][moved] = bank['face'][idx]
    route['exposure'][moved],route['peak'][moved],route['integral'][moved] = bank['wall'][idx].T
    target = bank['owner'].copy()
    target[moved] = bank['target'][idx]
    chain = np.zeros(len(choice),bool)
    chain[moved] = np.isin(target[moved],bank['owner'])
    shift = np.linalg.norm(xyz-prior['xyz'],axis=1)
    gap = cKDTree(xyz).query(xyz,k=2)[0][:,1]
    quality = np.full(len(choice),np.nan)
    quality[moved] = bank['confidence'][target[moved]]
    review = prior['review'] | (shift > 4.) | (gap < 1.) | (quality < .5)
    return dict(route, path=path, xyz=xyz, distance_um=np.linalg.norm(xyz-path[:,0],axis=1),
                length_um=np.nansum(np.linalg.norm(np.diff(path,axis=1),axis=2),axis=1),
                change_um=shift, gap_um=gap, moved=moved, interior=target, confidence=quality,
                replaced=chain, review=review)


def resolve(s, prior, bank, p):
    """Compare evidence-only chains with a second pass guarding coverage and collisions."""
    endpoint = paths.surface_value(dict(sample_xyz=s.v,sample_faces=s.f), prior['xyz'], bank['image'])
    first, cost = match(prior,bank,endpoint,p)
    final = guard(s,prior,bank,cost,p)
    return {k:result(prior,bank,q) for k,q in
            [('previous',np.full_like(first,-1)), ('competition',first), ('guarded',final)]}

