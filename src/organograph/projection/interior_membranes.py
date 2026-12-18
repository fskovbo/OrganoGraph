"""Tests for a transverse Bcat sheet or converging lateral walls inside the tissue."""
import numpy as np
from scipy import ndimage as ndi

from .interior_tracking import sample, unit, rays, _basis


def dot(x,y):
    return np.einsum('...i,...i->...',x,y)


def orientation(volume,points,axis):
    """Unconstrained local normal from the 3D image, independent of the tissue axis."""
    grid = np.arange(-3,4)*.36
    offsets = np.stack(np.meshgrid(grid,grid,grid,indexing='ij'),axis=-1)
    cube = sample(volume,points[:,None,None,None]+offsets)
    smooth = ndi.gaussian_filter(np.log(np.nan_to_num(cube,nan=700.).clip(400.)),(0,.67,.67,.67))
    gradients = np.stack(np.gradient(smooth,axis=(1,2,3)),axis=-1)
    gradients *= np.exp(-dot(offsets,offsets)/1.6)[...,None]
    g = gradients.reshape(len(points),-1,3)
    eig,v = np.linalg.eigh(g.swapaxes(1,2)@g)
    normal = v[:,:,2]
    normal *= np.where(dot(normal,axis)<0,-1.,1.)[:,None]
    return normal,1.-eig[:,1]/eig[:,2].clip(1.e-9)


def _profiles(volume,centers,normal,offsets):
    """Contrast to the brighter flank so a monotone gradient cannot count as a sheet."""
    x = centers[:,None]+offsets@_basis(normal)
    d = normal[:,None,None]*np.array([-1.55,-1.,0.,1.,1.55])[None,None,:,None]
    raw = sample(volume,x[:,:,None]+d)
    side = np.maximum(raw[:,:,:2].mean(2),raw[:,:,3:].mean(2))
    peak = raw[:,:,2]
    ratio = (peak-side)/np.maximum(side,800.)
    return np.nan_to_num(ratio,nan=-1.),peak


def _fit(volume,points,axis,fine):
    # Compare a tissue-parallel interface to nearby tilted sheets. Validate on
    # other rays at two larger radii and compare against unconstrained gradients.
    normal,coherence = orientation(volume,points,axis)
    basis = _basis(axis)
    uv = np.vstack((np.zeros((1,2)),.36*rays(8),.70*rays(12,.5)))
    if fine:
        uv = np.vstack((uv,.18*rays(8,.5),.52*rays(12)))
    candidates = unit(axis[:,None]+uv@basis)
    candidates = np.concatenate((candidates,normal[:,None]),axis=1)
    shift = np.array([-.28,0.,.28])
    centers = points[:,None,None]+shift[None,None,:,None]*axis[:,None,None]
    shape = (len(points),len(uv)+1,len(shift),3)
    x = np.broadcast_to(centers,shape).reshape(-1,3)
    n = np.broadcast_to(candidates[:,:,None],shape).reshape(-1,3)
    fit,_ = _profiles(volume,x,n,np.vstack((np.zeros((1,2)),.84*rays(6))))
    merit = np.clip(fit,-.45,1.05).mean(1).reshape(shape[:-1])
    merit -= .13*(1.-dot(candidates,axis[:,None]))[:,:,None]
    merit -= .065*abs(shift)
    winner = merit.reshape(len(points),-1).argmax(1)
    rows = np.arange(len(points))
    center = centers[rows,0,winner%len(shift)]
    chosen = candidates[rows,winner//len(shift)]
    score = merit[rows,winner//len(shift),winner%len(shift)]
    test = np.vstack((.38*rays(6,.5),1.25*rays(12,.5),1.86*rays(12)))
    val,raw = _profiles(volume,center,chosen,test)
    inner,ring,outer = np.split(val,[6,18],axis=1)
    return dict(point=center,normal=chosen,cosine=dot(chosen,axis),
                tensor_cosine=dot(normal,axis),coherence=coherence,fit=score,
                rise=np.median(inner,axis=1),ring=np.median(ring,axis=1),
                coverage=(ring>.14).mean(1),outer=(outer>.1).mean(1),
                opposed=(np.minimum(ring[:,:6],ring[:,6:])>.1).mean(1),
                observed=np.isfinite(raw).mean(1))


def planes(volume,points,axis,priority):
    if not np.allclose(np.linalg.norm(axis,axis=1),1.,atol=.001):
        raise ValueError('Sheet search requires a unit through-tissue axis')
    result = {}
    for fine in (False,True):
        idx = np.flatnonzero(priority==fine)
        for start in range(0,len(idx),96):
            ids = idx[start:start+96]
            out = _fit(volume,points[ids],axis[ids],fine)
            for k,v in out.items():
                if k not in result:
                    result[k] = np.empty((len(points),*v.shape[1:]),dtype=v.dtype)
                result[k][ids] = v
    return result


def peaks(signal,mask):
    """Propose interior peaks. The 3D test uses separate flank measurements."""
    smoothed = ndi.gaussian_filter1d(np.nan_to_num(signal),.77,axis=1)
    high = ndi.maximum_filter1d(smoothed,5,axis=1)
    side = np.maximum(np.roll(smoothed,3,axis=1),np.roll(smoothed,-3,axis=1))
    candidates = (high==smoothed) & (smoothed-side>.042*side.clip(800.)) & mask
    candidates[:,:3] = candidates[:,-3:] = False
    return np.where(candidates)


def crossing(escape,ids,x,point,normal):
    """Can a corridor leave the nucleus and pass the sheet at low Bcat cost?"""
    direction = escape['direction'][ids]
    w = dot(direction,normal)
    stop = dot(point-x,normal)/np.where(abs(w)>.40,w,1.)
    z = escape['depth']
    step = z[1]
    peak = escape['peak'][ids]
    count = escape['valid'][ids].sum(1)
    prior = np.maximum(0,np.floor((stop-2.1)/step)).astype(int)
    after = np.minimum(count-1,np.ceil((stop+2.1)/step).astype(int))
    ok = (stop>=1.8)&(stop<=z[np.maximum(count-1,0)]-.5)&(abs(w)>.40)
    row = np.arange(len(ids))
    before = peak[row,prior.clip(0,len(z)-1)]
    cost = peak[row,after.clip(0,len(z)-1)]
    near = abs(z-stop[:,None])<2.1
    exposure = np.where(near&escape['valid'][ids],escape['exposure'][ids],0.).max(1)
    return dict(block=np.where(ok,cost,np.nan),gain=np.where(ok,cost-before,np.nan),
                detour=np.where(ok,exposure,np.nan))


def taper(radius,contrast,z,valid):
    """Compare opposed wall spacings over a 3 µm approach from the nucleus.

    Use diameters to avoid crediting a center moving toward a single wall.
    Require positive local ridge evidence on both sides at both depths.
    """
    half = radius.shape[-1]//2
    width = radius[:,:,:half]+radius[:,:,half:]
    supported = np.minimum(contrast[:,:,:half],contrast[:,:,half:])>.075
    k = np.arange(len(z))
    def band(offsets):
        indices = np.clip(k[:,None]-np.sign(z[:,None]).astype(int)*np.array(offsets),0,len(k)-1)
        w = width[:,indices]
        ok = supported[:,indices] & valid[:,indices,None]
        total = ok.sum(2)
        return np.where(ok,w,0.).sum(2)/total.clip(1),total>=2
    base,b = band([5,6,7,8])
    near,n = band([0,1,2])
    keep = b&n&(abs(z)[None,:,None]>3.15)&valid[:,:,None]
    contracted = keep & (near<=3.65) & (base-near>=1.25) & (near<=.68*base)
    count = keep.sum(2).clip(1)
    return dict(narrow=contracted.sum(2),rays=keep.sum(2),
                diameter=(near*keep).sum(2)/count,drop=((base-near)*keep).sum(2)/count)


def sheet_seeds(volume,points,axis):
    """Locate crests on short parallel stacks, without using any nucleus location."""
    z = np.array([-1.38,-.50,0.,.50,1.38])
    lines = sample(volume,points[:,None]+axis[:,None]*z[:,None])
    peak = lines[:,2]
    flank = np.maximum(lines[:,0],lines[:,-1])
    ids = np.where((peak>lines[:,1])&(peak>=lines[:,3])&(peak-flank>.15*flank.clip(800.)))[0]
    keep = []
    for sl in range(0,len(ids),2048):
        i = ids[sl:sl+2048]
        n,coh = orientation(volume,points[i],axis[i])
        cosine = dot(n,axis[i])
        ok = (cosine>=.70)&(coh>.40)
        offsets = 1.15*rays(8)
        val,_ = _profiles(volume,points[i[ok]],n[ok],offsets)
        use = (val>.12).sum(1)>=5
        keep.append(i[ok][use])
    return np.concatenate(keep) if keep else np.empty(0,int)


def components(points,normal):
    """Connect nearby coplanar samples. Parallel sheets at distinct depths stay apart."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    i,j = cKDTree(points).query_pairs(1.88,output_type='ndarray').T
    delta = points[i]-points[j]
    ok = ((dot(normal[i],normal[j])>.79)&(abs(dot(delta,normal[i]))<.80)
          &(abs(dot(delta,normal[j]))<.80))
    graph = coo_matrix((np.ones(ok.sum()),(i[ok],j[ok])),shape=(len(points),)*2)
    return connected_components(graph,directed=False)[1]
