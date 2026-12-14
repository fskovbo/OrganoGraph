"""Select locally coherent Bcat mean bands from cached inward-normal profiles."""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

from .volume import reduce_surface_profiles
from .contrast import equalize_surface_contrast
from .binarize import local_surface_statistics
from ..segmentation.bcat import SurfaceGraph


@dataclass(frozen=True)
class AdaptiveParameters:
    starts_um: tuple = tuple(np.arange(1., 6.1, .5))
    radius_um: float = 8.
    site_spacing_um: float = 2.5
    flank_um: float = 1.5
    smooth_um: float = 3.
    min_patch_coverage: float = .7
    min_confidence: float = .2
    depth_penalty: float = .012
    ridge_weight: float = .4
    persistence_weight: float = .2

    def __post_init__(self):
        starts = np.asarray(self.starts_um, float)
        if (starts.ndim != 1 or 3. not in starts or not np.isfinite(starts).all()
                or starts[0] < 0 or np.any(np.diff(starts) <= 0)):
            raise ValueError('Provide increasing nonnegative starts including the 3 µm reference')
        scales = [self.radius_um, self.site_spacing_um, self.flank_um, self.smooth_um]
        weights = [self.ridge_weight, self.persistence_weight, self.depth_penalty]
        if not np.all(np.isfinite(scales+weights)) or min(scales)<=0 or min(weights)<0:
            raise ValueError('Use positive length scales and nonnegative weights')
        if (self.ridge_weight+self.persistence_weight > 1 or
                not 0 < self.min_patch_coverage <= 1 or not 0 < self.min_confidence <= 1):
            raise ValueError('Invalid score weights, coverage or confidence floor')


def _band(profiles, offsets, lo, hi):
    return reduce_surface_profiles(profiles, offsets, min_depth_um=lo, max_depth_um=hi)


def _variable_mean(profiles, offsets, starts):
    """Exact trapezoid integral of each 2 µm band, including fractional endpoints.

    Cached rays have one contiguous observed interval. Require the entire adaptive
    band, including both endpoints. Missing intervals are never bridged.
    """
    stop = starts + 2.
    lo = max(np.searchsorted(offsets, starts.min(), side='right')-1, 0)
    hi = np.searchsorted(offsets, stop.max())+1
    t = offsets[lo:hi]
    x = np.asarray(profiles[:,lo:hi], float)
    valid = np.isfinite(x[:,1:]) & np.isfinite(x[:,:-1])
    area = np.where(valid, (x[:,1:]+x[:,:-1])*.5*np.diff(t), 0.)
    integral = np.c_[np.zeros(len(x)), area.cumsum(axis=1)]
    length = np.c_[np.zeros(len(x)), (valid*np.diff(t)).cumsum(axis=1)]
    rows = np.arange(len(x))

    def at(depth):
        i = np.clip(np.searchsorted(t,depth,side='right')-1,0,len(t)-2)
        dt = depth-t[i]
        frac = dt/(t[i+1]-t[i])
        piece = dt*(x[rows,i]+.5*frac*(x[rows,i+1]-x[rows,i]))
        ok = valid[rows,i]
        return integral[rows,i]+np.where(ok,piece,0.), length[rows,i]+np.where(ok,dt,0.)

    a, la = at(starts)
    b, lb = at(stop)
    return np.where(lb-la >= 2.-1e-8, (b-a)*.5, np.nan)


def _safe_until(surface, normals, depths):
    """First sampled depth where any incident triangle folds or nearly collapses."""
    f = surface.f
    def cross(x):
        a,b,c = x[f].transpose(1,0,2)
        return np.cross(b-a,c-a)
    original = cross(surface.v)
    base = np.sum(original**2,axis=1)
    limit = np.full(len(surface.v),np.inf)
    for d in depths:
        incident = np.sum(cross(surface.v-d*normals)*original,axis=1) < .05*base
        ids = f[incident].ravel()
        limit[ids] = np.minimum(limit[ids],d)
    return limit


def _ridge_response(surface, normals, values, flank):
    """Positive two-sided ridges with support along the perpendicular direction.

    Interpolate directional probes from close vertices within three mesh edges.
    Six orientations share twelve tangent-plane probes, including opposite arms.
    """
    v = surface.v
    axis = np.eye(3)[np.argmin(abs(normals),axis=1)]
    u = np.cross(normals,axis)
    u /= np.linalg.norm(u,axis=1)[:,None]
    w = np.cross(normals,u)
    links = surface.graph.astype(bool)
    links.setdiag(True)
    reach = (links @ links @ links).tocsr()
    tree = cKDTree(v)
    valid = np.isfinite(values)
    data = np.where(valid,values,0.).astype(np.float32)
    mask = valid.astype(np.float32)
    probes = []
    for angle in np.arange(12)*np.pi/6:
        pos = v+flank*(np.cos(angle)*u+np.sin(angle)*w)
        distance, idx = tree.query(pos,k=3)
        rows = np.repeat(np.arange(len(v)),3)
        local = np.asarray(reach[rows,idx.ravel()]).ravel()
        weights = np.maximum(1.-(distance.ravel()/(.8*flank))**2,0.)**2 * local
        sample = csr_matrix((weights.astype(np.float32),(rows,idx.ravel())),shape=links.shape)
        mass = sample @ mask
        probes.append(np.divide(sample @ data,mass,out=np.full_like(data,np.nan),where=mass>1e-4))
    out = np.zeros_like(data)
    for k in range(6):
        side = np.maximum(probes[k],probes[k+6])
        along = np.minimum(probes[k+3],probes[(k+9)%12])
        peak = np.maximum(data-side,0.)
        continuation = np.clip(along-side,0.,peak)
        np.fmax(out,np.sqrt(peak*continuation),out=out)
    out[~valid] = 0.
    return out


def _neighborhoods(surface, p):
    """Overlapping 8 µm graph balls with one scoring site per occupied spatial bin."""
    # Binning only chooses evaluation sites. All averaging follows mesh edges.
    v = surface.v
    _, sites = np.unique(np.floor(v/p.site_spacing_um),axis=0,return_index=True)
    indices, distances, counts = [], [], []
    for batch in range(0,len(sites),48):
        d = dijkstra(surface.graph,indices=sites[batch:batch+48],limit=p.radius_um)
        i,j = np.nonzero(np.isfinite(d))
        indices.append(j.astype(np.int32))
        distances.append(d[i,j].astype(np.float32))
        counts.extend(np.bincount(i,minlength=len(d)))
    indptr = np.r_[0,np.cumsum(counts)]
    ids, dist = np.concatenate(indices),np.concatenate(distances)
    shape = (len(sites),len(v))
    balls = csr_matrix((surface.area[ids],ids,indptr),shape=shape)
    # Spatial interpolation weights are zero outside the sampled surface balls.
    kernel = np.exp(-.5*(dist/(p.radius_um/3))**2)
    spread = csr_matrix((kernel,ids,indptr),shape=shape).T.tocsr()
    return balls,spread


def _patch_percentiles(balls, values, residual):
    """Area-weighted P30, P90 and median absolute high-pass residual per band."""
    low,high,noise = np.zeros((3,balls.shape[0],values.shape[1]))
    for i in range(balls.shape[0]):
        lo,hi = balls.indptr[i:i+2]
        ids = balls.indices[lo:hi]
        a = values[ids]
        weight = balls.data[lo:hi,None]*np.isfinite(a)

        def percentiles(x, fractions):
            order = np.argsort(x,axis=0)
            mass = np.take_along_axis(weight,order,axis=0).cumsum(axis=0)
            sample = np.take_along_axis(x,order,axis=0)
            return [sample[(mass>=q*mass[-1]).argmax(axis=0),np.arange(x.shape[1])] for q in fractions]

        low[i],high[i] = percentiles(a,[.3,.9])
        noise[i] = percentiles(residual[ids],[.5])[0]*1.4826
    return low,high,noise


def _score(surface, normals, values, halves, p):
    """Return bounded per-band scores before gain, independent of any cell labels."""
    valid = np.isfinite(values)
    graph = surface.graph.copy()
    graph.data[:] = 1.
    count = graph @ valid.astype(float)
    neighbor_mean = (graph @ np.nan_to_num(values))/np.maximum(count,1.)
    residual = abs(values-neighbor_mean)
    ridge, first, last = np.split(_ridge_response(surface,normals,
        np.column_stack((values,*halves)),p.flank_um),3,axis=1)
    # Compare non-overlapping 1 µm half-bands, allowing one nearby mesh step of drift.
    nearby = graph.copy()
    nearby.data[:] = surface.graph.data <= p.flank_um
    nearby.eliminate_zeros()
    nearby.setdiag(1.)
    def dilate(x):
        return np.maximum.reduceat(x[nearby.indices],nearby.indptr[:-1],axis=0)
    persistent = np.minimum(ridge,np.minimum(dilate(first),dilate(last)))
    balls, spread = _neighborhoods(surface,p)
    low, high, noise = _patch_percentiles(balls,values,residual)
    area = balls @ valid.astype(float)
    coverage = area / np.asarray(balls.sum(axis=1))
    span = high-low
    relative = span/np.maximum(low,1e-8)
    snr = span/np.maximum(noise,1e-8)
    quality = np.clip((relative-.10)/.30,0.,1.)*np.clip((snr-2.)/4.,0.,1.)
    enough = (coverage>=p.min_patch_coverage) & np.isfinite(quality)
    mass = spread @ enough.astype(float)
    def interpolate(x):
        return (spread @ np.where(enough,x,0.))/np.maximum(mass,1e-8)
    def strength(x):
        # A spatial mean rewards repeated line evidence, with a bounded scale.
        return np.clip(8.*(balls @ x)/np.maximum(area*high,1e-8),0.,1.)
    contrast = interpolate(relative/(1.+relative))
    line = interpolate(strength(ridge))
    persistence = interpolate(strength(persistent))
    confidence = interpolate(quality)*np.clip(mass/np.maximum(spread @ np.ones((len(low),1)),1e-8),0.,1.)
    return dict(contrast=contrast, ridge=line, persistence=persistence, confidence=confidence)


def _smooth_selection(surface, preferred, fallback, scale):
    """Regularize offsets from 3 µm, pinning fallback vertices to zero offset."""
    free = ~fallback
    result = np.full(len(preferred),3.)
    if not free.any():
        return result
    mass = surface.area[free]
    matrix = diags(mass)+.5*scale**2*surface.laplacian[free][:,free]
    shift, info = cg(matrix,mass*(preferred[free]-3.),M=diags(1./matrix.diagonal()),rtol=1e-7)
    if info:
        raise RuntimeError('Depth field solve did not converge')
    result[free] += shift
    return np.clip(result,min(3.,preferred.min()),max(3.,preferred.max()))


def _select_band(surface, profiles, offsets, starts, fixed, folded, score, reliability, p):
    supported = np.isfinite(score)
    ids = np.argmax(np.where(supported,score,-np.inf),axis=1)
    fallback = ~supported.any(axis=1)
    preferred = np.where(fallback,3.,starts[ids])
    rows = np.arange(len(preferred))
    # Smoothing can land in a band with insufficient observations. Constrain
    # those locations too, so neighboring starts transition back toward 3 µm.
    for _ in range(3):
        start = _smooth_selection(surface,preferred,fallback,p.smooth_um)
        mean = _variable_mean(profiles,offsets,start)
        if len(starts)>1:
            j = np.clip(np.searchsorted(starts,start),1,len(starts)-1)
            t = (start-starts[j-1])/(starts[j]-starts[j-1])
            confidence = (1-t)*reliability[rows,j-1]+t*reliability[rows,j]
        else:
            confidence = reliability[:,0]
        invalid = ~np.isfinite(mean) | (confidence<p.min_confidence) | (folded<=start+2.)
        if not (invalid & ~fallback).any():
            break
        fallback |= invalid
    return dict(mean=np.where(fallback,fixed,mean),start=np.where(fallback,3.,start),
                confidence=np.where(fallback,0.,confidence),fallback=fallback)


def adaptive_projections(mesh, profiles, offsets_um, normals, parameters=None):
    """Compute contrast-only and ridge-guided 2 µm means, with fixed 3–5 µm fallback."""
    p = parameters or AdaptiveParameters()
    starts = np.asarray(p.starts_um,float)
    offsets = np.asarray(offsets_um,float)
    normals = np.asarray(normals,float)
    profiles = np.asarray(profiles)
    surface = SurfaceGraph(mesh)
    n = len(surface.v)
    if (offsets.ndim!=1 or profiles.shape!=(n,len(offsets)) or len(offsets)<2
            or starts[0]<offsets[0] or starts[-1]+2>offsets[-1]):
        raise ValueError('The normal profiles must span every requested 2 µm band')
    if normals.shape!=surface.v.shape or not np.allclose(np.linalg.norm(normals,axis=1),1.,atol=1e-5):
        raise ValueError('Expected unit normals in vertex order')
    folded = _safe_until(surface,normals,offsets[offsets<=starts[-1]+2.])
    values, first, last = np.empty((3,n,len(starts)))
    for j,d in enumerate(starts):
        band = _band(profiles,offsets,d,d+2.)
        if d==3.:fixed = band['mean']
        good = (band['coverage']>=1.-1e-8) & (folded>d+2.)
        values[:,j] = np.where(good,band['mean'],np.nan)
        first[:,j] = np.where(good,_band(profiles,offsets,d,d+1.)['mean'],np.nan)
        last[:,j] = np.where(good,_band(profiles,offsets,d+1.,d+2.)['mean'],np.nan)
    metrics = _score(surface,normals,values,(first,last),p)
    c, r, persistence, quality = (metrics[k] for k in ('contrast','ridge','persistence','confidence'))
    mixed = (1-p.ridge_weight-p.persistence_weight)*c+p.ridge_weight*r+p.persistence_weight*persistence
    diagnostics = dict(starts_um=starts, candidate_means=values, **metrics)
    ref = int(np.flatnonzero(starts==3.)[0])
    methods = dict(fixed=dict(mean=fixed,start=np.full(n,3.),fallback=np.zeros(n,bool),
                             confidence=np.where(np.isfinite(values[:,ref]),quality[:,ref],0.)))
    for name,evidence,reliability in [('contrast',c,quality),
            ('ridge',mixed,quality*np.clip((r+persistence)/.16,0.,1.))]:
        supported = np.isfinite(values) & (reliability>=p.min_confidence)
        score = quality*evidence-p.depth_penalty*(starts-starts[0])
        diagnostics[name+'_score'] = np.where(supported,score,np.nan)
        methods[name] = _select_band(surface,profiles,offsets,starts,fixed,folded,
                                     diagnostics[name+'_score'],reliability,p)
    return methods,diagnostics


def apply_reference_gain(mesh, mean, config):
    """Re-estimate local background on a new mean with notebook 04's gain settings."""
    stats = local_surface_statistics(mesh,mean,**{k:config[k] for k in
        ('radius_um','percentiles','min_valid_area_fraction','min_valid_vertices')})
    result = equalize_surface_contrast(mean,stats,**{k:config[k] for k in
        ('target_contrast','strength','gain_limits')})
    return {key: result[key] for key in ('equalized', 'background', 'signal_reference', 'local_contrast')}
