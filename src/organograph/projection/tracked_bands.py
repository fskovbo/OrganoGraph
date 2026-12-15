"""Compose layer flows, keep supported prefixes, and score aligned depth bands."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .adaptive import AdaptiveParameters, _score, _smooth_selection
from .membrane_tracking import _folded_tracks


STARTS = np.arange(1., 6.01, .5)


@dataclass(frozen=True)
class SearchParameters:
    layer_um: float = .5
    patch_um: float = 3.2
    coherence: float = 1.
    partial: bool = True
    adaptive_width: bool = True
    min_texture: float = .06
    max_loss: float = .01
    radius_um: float = 8.
    smooth_um: float = 3.
    depth_penalty: float = .012


def coherent_velocity(surface, n, flow, k, strength):
    """Average compatible tangent motion using anisotropic one-ring weights.

    Across-line neighbors and mismatched gradient axes contribute little.
    Near junctions (two strong eigenvalues) preserve the local estimate.
    Never promote an invalid step to a measured step.
    """
    u = flow['velocity'][k]
    axis = flow['across'][k]
    corr = flow['after'][k]
    error = flow['error'][k]
    rank = flow['rank'][k]
    texture = flow['texture'][k]
    drop = flow['before'][k]-corr
    ok = ((corr >= .75) & (error <= .25) & (texture >= .03) & (drop <= .05)
          & (np.linalg.norm(u, axis=1) <= 1.5))
    quality = np.clip((corr-.65)/.35, 0., 1.) * np.exp(-error/.25)
    quality *= np.clip(texture/.12, 0., 1.)
    quality = np.where(ok, quality, 0.)
    out = np.where(ok[:, None], u, 0.).astype(float)
    if strength:
        a, b = surface.edges.T
        edge = (surface.v[a]-surface.v[b])/surface.length[:, None]
        dot = lambda x, y: np.einsum('ij,ij->i', x, y)
        parallel = dot(axis[a], axis[b])**4
        along = np.exp(-2.*(dot(axis[a], edge)**2 + dot(axis[b], edge)**2))
        compatible = np.exp(-np.sum((out[a]-out[b])**2, axis=1)/.8**2)
        w = parallel * along * compatible * (1.-rank[a]) * (1.-rank[b])
        w = np.where(ok[a] & ok[b] & (dot(n[a], n[b]) > .8), w, 0.)
        rows, cols = np.r_[a,b], np.r_[b,a]
        weight = strength * np.r_[w,w] * quality[cols]
        mass = .35 + quality
        total = mass + np.bincount(rows, weights=weight, minlength=len(n))
        for dim in range(3):
            add = np.bincount(rows, weights=weight*out[cols,dim], minlength=len(n))
            out[:,dim] = (out[:,dim]*mass + add)/total
        out -= dot(out, n)[:, None]*n
    return np.column_stack((out, texture, drop, quality, ok)).astype(np.float32)


def _sample_slab(points, normal, width, inputs):
    """Resample the actual TIFF along the shifted ray. Never fill a label gap."""
    step = round(width/.25)
    result = np.zeros(len(points), np.float32)
    spacing = np.asarray(inputs['spacing_zyx'])[::-1]
    origin = np.asarray(inputs['origin_xyz'])
    for j in range(step+1):
        xyz = points+(.5*width-.25*j)*normal
        coords = ((xyz-origin)/spacing).T[::-1]
        x = map_coordinates(inputs['image'], coords, order=1, output=np.float32,
                            prefilter=False, cval=np.nan)
        labels = map_coordinates(inputs['labels'], coords, order=0, prefilter=False, cval=0)
        x[labels != inputs['label_id']] = np.nan
        result += x * (.5 if j in (0,step) else 1.)
    return result/step


def _transport(tree, reach, points, base_ids, last_ids, n, motion):
    """Sample flow near the transported location on the same connected sheet."""
    distance, idx = tree.query(points, k=3)
    local = np.asarray(reach[np.repeat(last_ids, 3), idx.ravel()]).reshape(idx.shape)
    aligned = np.einsum('bi,bji->bj', n[base_ids], n[idx]) > .8
    good = local & aligned & (distance < 1.6) & (motion[idx,6] > 0)
    # Require the nearest sample to be supported, even if neighbors are good.
    weights = good / (distance**2 + .0025)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1.e-10)
    flow = np.einsum('ij,ijk->ik', weights, np.nan_to_num(motion[idx,:6]))
    return flow, idx[:,0], good[:,0]


def build_tracks(surface, inputs, flow, strength, *, starts=STARTS):
    """Trace each start to 4 µm or first invalid step, caching step diagnostics."""
    starts = np.asarray(starts, float)
    n = np.asarray(inputs['normals'], float)
    width = float(flow['layer_um'])
    length = round(4./width)
    stride = min(width, .5)
    steps = round(width/stride)
    profile = inputs['profiles']
    first = flow['centers'][0] - width/2
    offsets = (starts-first)/stride
    if (starts.ndim != 1 or not starts.size or np.any(np.diff(starts) <= 0)
            or not np.allclose(offsets, np.rint(offsets)) or starts[0] < first
            or starts[-1]+4. > inputs['offsets'][-1]):
        raise ValueError('Starts must lie on the layer grid with four µm of profile available')
    shape = (len(n), len(starts), length)
    raw, aligned, tex, loss, reliability = np.full((5,*shape), np.nan, np.float32)
    displacement = np.full((*shape, 3), np.nan, np.float32)
    previous = np.empty(shape[:2], np.int32)
    reach = surface.graph.astype(bool)
    reach.setdiag(True)
    reach = reach @ reach @ reach
    for s, start in enumerate(starts):
        for j in range(length):
            lo = round((start+j*width)/.25)
            hi = lo + round(width/.25)
            band = profile[:, lo:hi+1].astype(float)
            mean = .5*(band[:,:-1]+band[:,1:]).mean(axis=1)
            raw[:,s,j] = np.where(flow['safe'] > (hi*.25), mean, np.nan)
        aligned[:,s,0] = raw[:,s,0]
        displacement[:,s,0] = 0.
        previous[:,s] = np.arange(len(n))
        tex[:,s,0], loss[:,s,0], reliability[:,s,0] = 1., 0., 1.

    for k, depth in enumerate(flow['centers']):
        motion = coherent_velocity(surface, n, flow, k, strength)
        sheet = surface.v - depth*n
        tree = cKDTree(sheet)
        for s, start in enumerate(starts):
            delta = k - round(offsets[s])
            j = delta//steps
            if delta % steps or not 0 <= j < length-1:
                continue
            ids = np.flatnonzero(np.isfinite(aligned[:,s,j]) & np.isfinite(raw[:,s,j+1]))
            if not len(ids):
                continue
            if j == 0:
                move, nearest, valid = motion[ids,:6], ids, motion[ids,6] > 0
            else:
                points = sheet[ids] + displacement[ids,s,j]
                move, nearest, valid = _transport(tree, reach, points, ids, previous[ids,s], n, motion)
            ids, move = ids[valid], move[valid]
            previous[ids,s] = nearest[valid]
            normal = n[ids]
            vel = move[:,:3]
            tangent = vel - np.sum(normal*vel, axis=1)[:,None]*normal
            shift = displacement[ids,s,j] + width*tangent
            center = sheet[ids] - width*normal + shift
            aligned[ids,s,j+1] = _sample_slab(center, normal, width, inputs)
            displacement[ids,s,j+1] = shift
            tex[ids,s,j+1], loss[ids,s,j+1], reliability[ids,s,j+1] = move[:,3:6].T

    centers = width*(np.arange(length)+.5)
    for s, start in enumerate(starts):
        positions = surface.v[:,None] - (start+centers)[None,:,None]*n[:,None] + displacement[:,s]
        positions[~np.isfinite(aligned[:,s])] = np.nan
        bad = _folded_tracks(surface, positions)
        aligned[:,s][bad] = np.nan
    displacement[~np.isfinite(aligned)] = np.nan
    return dict(raw=raw, aligned=aligned, texture=tex, loss=loss, quality=reliability,
                displacement=displacement, layer_um=width, strength=strength)


def band_means(bank, p, width_um):
    """Return full and half-band means, prefix lengths and tracked contributions."""
    step = float(bank['layer_um'])
    count = round(width_um/step)
    if count < 2 or count > bank['raw'].shape[-1]:
        raise ValueError('A candidate requires at least two sampled layers')
    sl = np.s_[:, :, :count]
    x = bank['aligned'][sl]
    raw = bank['raw'][sl]
    good = (np.isfinite(x) & (bank['texture'][sl] >= p.min_texture)
            & (bank['loss'][sl] <= p.max_loss))
    good = np.logical_and.accumulate(good, axis=2)
    length = good.sum(axis=2)
    tracked = (length >= max(2, round(1./step))) if p.partial else (length == count)
    # Revert to the same straight band if the track has too little support.
    use = np.where(tracked[:,:,None], good, np.isfinite(raw))
    size = np.where(tracked, length, count)
    values = np.where(tracked[:,:,None], x, raw)
    weight = np.ones_like(values)
    if p.partial:
        # Accumulated uncertainty downweights later steps only on short tracks.
        confidence = np.cumprod(.7 + .3*bank['quality'][sl], axis=2)
        weight = np.where((tracked & (length < count))[:,:,None], confidence, 1.)
    valid = tracked | np.isfinite(raw).all(axis=2)
    order = np.arange(count)[None,None,:]
    first = np.clip(size[:,:,None]*.5-order, 0., 1.)
    def average(fraction):
        w = np.where(use, weight*fraction, 0.)
        return np.where(valid, (np.nan_to_num(values)*w).sum(axis=2)/np.maximum(w.sum(axis=2), 1.e-8), np.nan)
    return dict(mean=average(1.), first=average(first), last=average(1.-first),
                size=size.astype(np.int16), tracked=tracked, partial=tracked & (length<count))


def candidate_scores(surface, normals, bank, p, width_um):
    """Apply the original ridge objective to already aligned candidate images."""
    b = band_means(bank, p, width_um)
    params = AdaptiveParameters(radius_um=p.radius_um)
    metrics = _score(surface, normals, b['mean'], (b.pop('first'), b.pop('last')), params)
    c, r, persist, q = (metrics[k] for k in ('contrast', 'ridge', 'persistence', 'confidence'))
    reliability = q*np.clip((r+persist)/.16, 0., 1.)
    good = np.isfinite(b['mean']) & (reliability >= params.min_confidence)
    evidence = q*(.4*c + .4*r + .2*persist)
    b['score'] = np.where(good, evidence, np.nan).astype(np.float32)
    b['confidence'] = reliability.astype(np.float32)
    return b


def widths(p):
    if not p.adaptive_width:
        return (2.,)
    return (1., 2., 4.) if p.layer_um <= .5 else (2., 4.)


def select_bands(surface, candidates, fixed, p, straight_scores=None, *, starts=STARTS, fallback_start=3.):
    """Smooth preferences, then select a real, supported path at each vertex.

    No mixing between trajectories. Ties in width go to the 2 µm reference.
    If no path is supported the measured fixed band is retained.
    """
    options = [2.] + [w for w in widths(p) if w != 2.]
    scores = np.stack([candidates[w]['score'] for w in options], axis=1)
    starts = np.asarray(starts, float)
    if starts.shape != (scores.shape[-1],):
        raise ValueError('Provide one start depth per candidate column')
    scores -= p.depth_penalty*(starts-starts[0])
    if straight_scores is not None:
        if len(options) != 1:
            raise ValueError('The straight score control is defined for 2 µm')
        scores[:, 0] = straight_scores
    n = len(fixed)
    supported = np.isfinite(scores)
    fallback = ~supported.any(axis=(1, 2))
    scores = np.where(supported, scores, -np.inf)
    best = scores.reshape(n,-1).argmax(axis=1)
    pref = starts[best % len(starts)]
    # The shared smoother pins fallback vertices to a reference value of 3.
    shift = 3. - fallback_start
    start = _smooth_selection(surface, pref + shift, fallback, p.smooth_um) - shift
    w = np.asarray(options)
    if len(options) > 1:
        target = w[best//len(starts)]
        width = _smooth_selection(surface, target + 1., fallback, p.smooth_um) - 1.
    else:
        width = np.full(n, 2.)
    distance = (starts[None, None, :]-start[:, None, None])**2
    distance = distance + .25*(w[None, :, None]-width[:, None, None])**2
    # Snap to nearest valid start and thickness. Score resolves close ties.
    merit = np.where(supported, .02*scores-distance, -np.inf)
    chosen = merit.reshape(n,-1).argmax(axis=1)
    wi, si = np.divmod(chosen, len(starts))
    def take(name):
        out = np.empty(n, candidates[2.][name].dtype)
        for j, width in enumerate(options):
            rows = np.flatnonzero(wi == j)
            out[rows] = candidates[width][name][rows, si[rows]]
        return out
    invalid = fallback | ~np.isfinite(take('mean'))
    result = dict(mean=np.where(invalid, fixed, take('mean')),
                  start=np.where(invalid, fallback_start, starts[si]), width=np.where(invalid, 2., w[wi]),
                  used_um=np.where(invalid, 2., take('size')*p.layer_um),
                  tracked=take('tracked') & ~invalid, partial=take('partial') & ~invalid,
                  fallback=invalid, confidence=np.where(invalid, 0., take('confidence')))
    return result
