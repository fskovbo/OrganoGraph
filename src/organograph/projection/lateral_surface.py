"""Sample and compare Bcat along apical columns without changing mesh geometry."""
from types import SimpleNamespace
import igl
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix, diags

from . import lateral
from .membrane_tracking import _basis, _folded_tracks
from ..segmentation.bcat import SurfaceGraph


def subdivide(record):
    """Add exactly one sampling site at the midpoint of each existing edge."""
    old = record['sample_xyz']
    v, f = igl.upsample(old, record['sample_faces'], 1)
    n = len(old)
    edges = igl.edges(f)
    links = edges[(edges[:, 0] < n) & (edges[:, 1] >= n)]
    parents = links[links[:, 1].argsort(), 0].reshape(-1, 2)
    np.testing.assert_allclose(v[n:], old[parents].mean(axis=1))
    surface = SurfaceGraph(SimpleNamespace(v=v, f=f))
    surface.parents = parents
    surface.n = lateral.unit(lift(surface, record['normals_xyz']))
    return surface


def lift(surface, data):
    return np.concatenate((data, data[surface.parents].mean(axis=1)))


def fluorescence(volume, xyz):
    """Trilinear sampling in XYZ with a nearest-label tissue test."""
    coords = ((xyz-volume['origin_xyz'])/volume['spacing_zyx'][::-1])[:, ::-1].T
    values = ndi.map_coordinates(volume['image'], coords, order=1, output=np.float32, cval=np.nan)
    values[~lateral.tissue(volume, xyz)] = np.nan
    return values


def dense_reference(surface, record, volume):
    """Preserve notebook 22 at old vertices. Resample the TIFF at new sites.

    Interpolate bands and transverse offsets between the two parent traces,
    never their intensities. A straight parent contributes zero offset.
    """
    t = record['tracking']
    n = len(t['mean'])
    start = lift(surface, t['start'])
    width = np.round(2*lift(surface, t['used_um']))*.5
    x, normal = surface.v[n:], surface.n[n:]
    total = np.zeros(len(x))
    last = np.zeros_like(record['sample_xyz'])
    for j in range(t['trajectory_xyz'].shape[1]):
        depth = t['start']+.25+.5*j
        pos = t['trajectory_xyz'][:, j]
        shift = pos-record['sample_xyz']-record['normals_xyz']*depth[:, None]
        last = np.where(np.isfinite(shift), shift, last)
        take = j < 2*width[n:]
        if not take.any():
            break
        mid = x[take]+normal[take]*(start[n:][take, None]+.25+.5*j)
        mid += last[surface.parents[take]].mean(axis=1)
        offset = .25*normal[take]
        total[take] += .25*(fluorescence(volume, mid-offset)+2*fluorescence(volume, mid)
                            +fluorescence(volume, mid+offset))
    return np.r_[t['mean'], total/(2*width[n:])], start, width


def columns(surface, volume, direction, p, *, normal_mix=.18, depth_um=8.):
    """Follow a continuous family of columns with a common arc-length coordinate.

    Integrate at 0.5 µm steps using midpoint directions. Sample every 0.25 µm,
    stopping at folds or after leaving the first contiguous tissue interval.
    """
    n = len(surface.v)
    count = round(depth_um/.5)
    pts = np.empty((n, count+1, 3), np.float32)
    raw = np.empty((n, 2*count+1), np.float32)
    pts[:, 0] = surface.v
    raw[:, 0] = fluorescence(volume, surface.v)
    d = surface.n
    valid = np.ones(n, bool)
    for k in range(count):
        x = pts[:, k].astype(float)
        # Reverse because the field points from basal toward apical.
        velocity = -lateral.sample(direction, x+.25*d, volume, p)
        norm = np.linalg.norm(velocity, axis=1)
        velocity = lateral.unit(velocity)
        valid &= (norm > .35) & (lateral.dot(d, velocity) > .05)
        mix = normal_mix*np.exp(-k/4.)
        d = lateral.unit((1.-mix)*velocity+mix*surface.n)
        pts[:, k+1] = x+.5*d
        raw[:, 2*k+1] = fluorescence(volume, x+.25*d)
        raw[:, 2*k+2] = fluorescence(volume, pts[:, k+1])
        raw[~valid, 2*k+1:2*k+3] = np.nan
    folded = _folded_tracks(surface, pts)
    raw[:, 1:][np.repeat(folded[:, 1:], 2, axis=1)] = np.nan
    seen = np.logical_or.accumulate(np.isfinite(raw), axis=1)
    ended = np.logical_or.accumulate(seen & ~np.isfinite(raw), axis=1)
    raw[ended] = np.nan
    return raw, pts


def integrate(raw, start, width, fallback):
    """Quadrature over a complete selected interval, or the supplied reference."""
    i = np.arange(len(raw))
    j = np.rint(start*4).astype(int)
    steps = np.rint(width*4).astype(int)
    if np.any(j < 0) or np.any(steps < 1) or np.any(j+steps >= raw.shape[1]):
        raise ValueError('Selected interval outside sampled trajectory')
    result = np.zeros(len(i))
    for k in range(steps.max()+1):
        ids = i[steps >= k]
        x = raw[ids, j[ids]+k]
        result[ids] += np.where((k == 0) | (steps[ids] == k), .5*x, x)
    return np.where(np.isfinite(result), result/steps, fallback), np.isfinite(result)


def _mean_operator(surface, weights):
    a, b = surface.edges.T
    adjacency = coo_matrix((np.r_[weights, weights], (np.r_[a,b], np.r_[b,a])),
                           shape=surface.graph.shape).tocsr()
    mass = adjacency @ np.ones(len(surface.v))
    return diags(1./mass.clip(1.e-10)) @ adjacency + diags((mass < 1.e-10).astype(float))


def ridge_weights(surface, values):
    """Estimate a tangent-plane structure tensor and favor edges along a ridge."""
    a, b = surface.edges.T
    edge = (surface.v[a]-surface.v[b])/surface.length[:, None]
    valid = np.isfinite(values[a]+values[b])
    diff = np.nan_to_num(values[a]-values[b])
    strength = (diff/surface.length)**2
    # Average gradient dyads on the surface, then express them in local frames.
    smooth = _mean_operator(surface, np.ones(len(a)))
    basis = _basis(surface.n)
    tensor = np.zeros((len(values), 2, 2))
    for j, k in zip(*np.triu_indices(3)):
        u = edge[:, j]*edge[:, k]*strength
        v = np.bincount(a, weights=u, minlength=len(values))+np.bincount(b, weights=u, minlength=len(values))
        for _ in range(4):
            v = .25*v+.75*(smooth @ v)
        proj = basis[:, :, j, None]*basis[:, None, :, k]
        tensor += v[:, None, None]*(proj if j == k else proj+proj.transpose(0, 2, 1))
    eigen, axes = np.linalg.eigh(tensor)
    across = np.einsum('ij,ijk->ik', axes[:, :, 1], basis)
    coherence = (eigen[:, 1]-eigen[:, 0])/eigen.sum(axis=1).clip(1.e-9)
    cross = lateral.dot(edge, across[a])**2+lateral.dot(edge, across[b])**2
    align = lateral.dot(across[a], across[b])**2
    along = np.exp(-3.5*cross)*align*np.sqrt(coherence[a]*coherence[b])
    return along*valid, coherence, across


def filter_along(surface, values, *, iterations=3, amount=.72, scale=1700.):
    """Diffuse along ridges and protect junctions, sharp steps and missing sites."""
    a, b = surface.edges.T
    along, coherence, across = ridge_weights(surface, values)
    diff = np.nan_to_num(values[a]-values[b])
    w = along*np.exp(-.5*(diff/scale)**2)
    op = _mean_operator(surface, w)
    out = np.nan_to_num(values).copy()
    fraction = amount*np.clip((coherence-.03)/.25, 0., 1.)
    for _ in range(iterations):
        out += fraction*(op @ out-out)
    out[~np.isfinite(values)] = np.nan
    return out, coherence, across



def _diffuse(op, x, steps):
    for _ in range(steps):
        x = .25*x + .75*(op @ x)
    return x


def depth_scores(surface, raw, *, starts=(.5, 1., 1.5, 2., 2.5, 3., 3.5),
                 widths=(1.5, 2., 3.)):
    """Local contrast and reproducibility of ridges through successive slabs."""
    bands = np.array([(s, w) for s in starts for w in widths])
    early, late = [], []
    for s, w in bands:
        i, count = round(s*4), round(w*2)
        def mean(j):
            x = raw[:, j:j+count+1]
            return (.5*x[:, 0]+x[:, 1:-1].sum(axis=1)+.5*x[:, -1])/count
        early.append(mean(i))
        late.append(mean(i+count))
    a, b = np.stack(early, axis=1), np.stack(late, axis=1)
    valid = np.isfinite(a+b).astype(np.float32)
    a, b = np.nan_to_num(a)*valid, np.nan_to_num(b)*valid
    op = _mean_operator(surface, np.ones(len(surface.edges))).astype(np.float32)
    n = round(2./(.75*np.mean(surface.length**2)))
    def local(x):
        return _diffuse(op, x, n)
    support = local(valid)
    a0, b0 = local(a)/support.clip(.01), local(b)/support.clip(.01)
    # Compare deviations from local background, so a diffuse bright wall
    # cannot win solely by being much brighter than a lateral membrane.
    ea, eb = (a-a0)*valid, (b-b0)*valid
    scale = np.maximum(600., .5*(a0+b0))
    contrast = np.minimum(.5*abs(ea+eb)/scale, .65)
    persistence = np.where(ea*eb > 0, np.minimum(abs(ea), abs(eb))/scale, 0.)
    score = local(.5*contrast + .5*np.minimum(persistence, .65))
    score *= np.clip((support-.5)/.4, 0., 1.)
    return bands, score, valid.astype(bool)


def select_depth(surface, bank, reference, *, center_um=2.2, width_um=2.25, smooth_um=1.8,
                 preference=.04, temperature=.016):
    """Choose one measured band per site, encouraging continuity along ridges."""
    bands, score, valid = bank
    s, w = bands.T
    along = ridge_weights(surface, reference)[0]
    op = _mean_operator(surface, .12+along).astype(np.float32)
    steps = max(1, round(2*smooth_um**2/(.75*np.mean(surface.length**2))))
    energy = score-preference*((s+.5*w-center_um)**2 + .75*(w-width_um)**2)
    # Regularize the preferred depth and width. Avoid per-vertex switching
    # between competing peaks while retaining shallow-to-deep variation.
    weights = np.exp((energy-energy.max(axis=1, keepdims=True))/temperature)*valid
    target = np.column_stack((weights@bands, weights.sum(axis=1)))
    smoothed = _diffuse(op, target, steps)
    center = smoothed[:, :2]/smoothed[:, 2:].clip(1.e-6)
    dist = ((center[:, 0:1]-s)**2 + .5*(center[:, 1:]-w)**2)
    choose = np.where(valid, dist-1.5*energy, np.inf).argmin(axis=1)
    selected = bands[choose].copy()
    # Use quarter-micron starts and half-micron widths when supported.
    want = np.round(center*[4.,2.])/[4.,2.]
    floor = np.min(np.where(valid, s, np.inf), axis=1)
    ceiling = np.max(np.where(valid, s+w, -np.inf), axis=1)
    ok = (want[:, 0] >= floor) & (want.sum(axis=1) <= ceiling) & (want[:, 1] >= 1.)
    selected[ok] = want[ok]
    return selected[:, 0], selected[:, 1]



def register(surface, volume, points, *, gain=.65, memory=.80):
    """Align the remaining inter-layer motion in a moving tangent frame.

    Estimate 3D image gradients transverse to each curved trajectory. Fit a
    regularized translation over a connected patch. A movement needs local
    texture, and the shifted patch must reduce the measured residual. Bound
    accumulated displacement to avoid erasing the apical spatial reference.
    """
    s = _mean_operator(surface, np.ones(len(surface.edges))).astype(np.float32)
    n = len(points)
    steps = max(1, round(2*.95**2/(.75*np.mean(surface.length**2))))
    def avg(x):
        return _diffuse(s, x, steps)
    def bound(x, r):
        return x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True)/r, 1.)

    corrected = points.copy()
    offset = np.zeros_like(points[:, 0])
    raw = np.empty((n, 2*points.shape[1]-1), np.float32)
    raw[:, 0] = fluorescence(volume, points[:, 0])
    a = raw[:, 0]
    for k in range(1, points.shape[1]):
        prev = corrected[:, k-1]
        x = points[:, k]+memory*offset
        b = fluorescence(volume, x)
        if k >= 3:
            forward = lateral.unit(points[:, k]-points[:, k-1])
            basis = _basis(forward).astype(np.float32)
            middle = .5*(prev+x)
            grad = np.zeros_like(x)
            for vec in basis.transpose(1, 0, 2):
                v = fluorescence(volume, middle+.32*vec)-fluorescence(volume, middle-.32*vec)
                grad += vec*(v/.64)[:, None]
            mask = (np.isfinite(grad).all(axis=1) & np.isfinite(a+b)).astype(np.float32)
            grad = np.nan_to_num(grad)*mask[:, None]
            diff = np.nan_to_num(a-b)*mask
            residual = diff-avg(diff)/avg(mask).clip(.01)
            gram = avg((grad[:, :, None]*grad[:, None, :]).reshape(-1, 9)).reshape(-1,3,3)
            rhs = avg(grad*residual[:, None])
            penalty = .085*np.trace(gram, axis1=1, axis2=2)+150.**2
            gram[:, np.arange(3), np.arange(3)] += penalty[:, None]
            delta = np.linalg.solve(gram, rhs[:, :, None])[..., 0]
            delta -= lateral.dot(forward, delta)[:, None]*forward
            delta = bound(delta, .34)
            candidate = fluorescence(volume, x+delta)
            check = np.isfinite(candidate)*mask
            before = avg(residual**2*check)
            after = avg((residual+np.nan_to_num(b-candidate))**2*check)
            trust = np.clip((before-after)/(.22*before+500.), 0., 1.)
            offset = bound(memory*offset+gain*(trust*check)[:, None]*delta, 1.1)
            x = points[:, k]+offset
            b = fluorescence(volume, x)
        corrected[:, k] = x
        raw[:, 2*k-1] = fluorescence(volume, .5*(prev+x))
        raw[:, 2*k] = b
        a = b
    folds = _folded_tracks(surface, corrected)
    raw[:, 1:][np.repeat(folds[:, 1:], 2, axis=1)] = np.nan
    ended = np.logical_or.accumulate(np.logical_or.accumulate(np.isfinite(raw), axis=1)
                                    & ~np.isfinite(raw), axis=1)
    raw[ended] = np.nan
    return raw, corrected



def project(record, volume, field, p):
    """Common mesh and controls for isolating the effect of basal guidance."""
    surface = subdivide(record)
    dense, start, width = dense_reference(surface, record, volume)
    fields = dict(reference=lift(surface, record['tracking']['mean']), dense=dense)
    paths = {}
    for method in ('local', 'apical_only', 'direction'):
        raw, pts = columns(surface, volume, field[method], p)
        fields[method], _ = integrate(raw, start, width, dense)
        paths[method] = raw

    # Compare directions on exactly the same coherent depth interval.
    bank = depth_scores(surface, raw)
    start, width = select_depth(surface, bank, fields['direction'])
    for method, tag in [('local', 'tensor_matched'), ('apical_only', 'apical_matched'),
                        ('direction', 'coherent')]:
        fields[tag], valid = integrate(paths[method], start, width, dense)

    # Keep correction and depth alternatives for inspection, before filtering.
    aligned, shifted = register(surface, volume, pts[:, :14])
    aligned[~np.isfinite(raw[:, :aligned.shape[1]])] = np.nan
    fields['registered'], registered = integrate(aligned, start, width, fields['coherent'])
    fields['filtered'], ridge, _ = filter_along(surface, fields['coherent'], iterations=4)
    for tag, center, size, penalty in [('deeper', 2.6, 2.25, .011), ('wide', 2.15, 2.75, .06)]:
        s, w = select_depth(surface, bank, fields['direction'], center_um=center, width_um=size,
                            preference=penalty)
        fields[tag] = integrate(raw, s, w, dense)[0]
    idx = np.arange(len(pts))
    mid = pts[idx, np.rint(2*start+width).astype(int)]
    extras = dict(sample_xyz=surface.v, sample_faces=surface.f, normals_xyz=surface.n,
                  trajectory_xyz=pts, registered_xyz=shifted, start=start, width=width,
                  measured=valid, registered=registered, ridge=ridge,
                  roundtrip_um=lift(surface, field['roundtrip_um']))
    for k in ('basal_fraction', 'basal_support', 'apical_support', 'strength'):
        extras[k] = lateral.sample(field[k][None], mid, volume, p)[:, 0]
    return surface, fields, extras

