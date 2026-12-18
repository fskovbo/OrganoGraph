"""Follow cell interiors and surrounding Bcat ridges through registered 3D images."""
import numpy as np
from scipy import ndimage as ndi

from .membrane_tracking import _basis


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1.e-10)


def sample(volume,xyz):
    """Trilinear sampling in µm. Keep missing voxels distinct from dim signal."""
    coords = ((xyz-volume['origin_xyz'])/volume['spacing_zyx'][::-1])[...,::-1]
    return ndi.map_coordinates(volume['image'],np.moveaxis(coords,-1,0),
                               order=1,output=np.float32,cval=np.nan)


def frame(path):
    """Transport a transverse frame continuously along each curved reference."""
    heading = unit(ndi.gaussian_filter1d(np.gradient(path,axis=1),2.,axis=1,mode='nearest'))
    u = np.empty_like(heading)
    u[:,0] = _basis(heading[:,0])[:,0]
    for k in range(1,len(path[0])):
        n = heading[:,k]
        u[:,k] = unit(u[:,k-1]-(u[:,k-1]*n).sum(1)[:,None]*n)
    return np.stack((u,np.cross(heading,u),heading),axis=2)


def columns(nuclei,basal,apical,step=.45):
    """Negative distances go toward the basal mesh, positive toward the lumen."""
    paths,distances = [],[]
    for x,b,route in zip(nuclei,basal,apical):
        curve = route[np.isfinite(route).all(1)]
        if len(curve)<2 or np.linalg.norm(curve[0]-x)>1.e-4:
            raise ValueError('Nuclear coordinates and projection path disagree')
        d = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(curve,axis=0),axis=1))]
        paths.append(np.vstack([b,curve]))
        distances.append(np.r_[-np.linalg.norm(b-x),d])
    extent = np.array([[d[0],d[-1]] for d in distances])
    z = step*np.arange(np.floor(extent[:,0].min()/step),np.ceil(extent[:,1].max()/step)+1)
    ref = np.stack([np.column_stack([np.interp(z,d,v) for v in curve.T])
                    for curve,d in zip(paths,distances)])
    valid = (z>=extent[:,0,None])&(z<=extent[:,1,None])
    # Avoid a degenerate frame in the padded sections, even at very short ends.
    for p,d,c in zip(ref,distances,paths):
        p += np.minimum(0.,z-d[0])[:,None]*unit(c[1]-c[0])
        p += np.maximum(0.,z-d[-1])[:,None]*unit(c[-1]-c[-2])
    return z,ref,valid,extent


def _follow(cost,shift,penalty,restraint):
    """Shortest path over the transverse candidate lattice, anchored at the nucleus."""
    n,m,k = cost.shape
    d = np.sum((shift[:,None]-shift)**2,axis=-1)
    near = np.argsort(d,axis=1)[:,:9]
    step = d[np.arange(k)[:,None],near]
    transition = np.where(step<=.51,penalty*step,np.inf)
    anchor = np.sum(shift**2,axis=1)
    links = np.empty((n,m,k),np.int16)
    acc = np.broadcast_to(np.where(anchor==0.,0.,np.inf),(n,k))
    for j in range(1,m):
        trial = acc[:,near]+transition
        best = trial.argmin(2)
        links[:,j] = near[np.arange(k),best]
        acc = trial.min(2)+cost[:,j]+restraint*anchor
    route = np.empty((n,m),int)
    route[:,-1] = acc.argmin(1)
    for j in range(m-1,0,-1):
        route[:,j-1] = links[np.arange(n),j,route[:,j]]
    return shift[route]


def track(volume,z,ref,valid,extent,*,batch=42):
    """Trace both ways, avoiding membrane crossings while keeping opposing walls visible.

    The dense path is a diagnostic continuation. Neither a crossing nor an
    endpoint is assumed to belong to the nucleus. Odd sections are withheld
    from two of the fits to compare search widths on the same measurements.
    """
    axes = frame(ref)
    coord = np.arange(-12,13)*.5
    grid = np.stack(np.meshgrid(coord,coord,indexing='ij'),axis=-1).reshape(-1,2)
    shift = grid[np.linalg.norm(grid,axis=1)<=2.51]
    i,j = np.rint(shift.T/.5).astype(int)+12
    variants = {'stiff':(1.05,.17,True),'wide':(.43,.055,True),
                'balanced':(.68,.095,True),'full':(.68,.095,False)}
    results = {label:np.zeros_like(ref) for label in variants}
    mid = np.argmin(abs(z))
    for start in range(0,len(ref),batch):
        sl = slice(start,start+batch)
        rows,cols = np.where(valid[sl])
        cross = axes[sl][rows,cols,:2]
        xyz = ref[sl][rows,cols,None,:]+grid@cross
        raw = sample(volume,xyz).reshape(-1,25,25)
        ok = np.isfinite(raw)
        sm = ndi.gaussian_filter(np.nan_to_num(raw),(0,.74,.74))
        sm /= ndi.gaussian_filter(ok.astype('f'),(0,.74,.74)).clip(.01)
        center = sm[:,i,j]
        flank = np.stack([sm[:,i+u,j+v] for u,v in
                          [(4,0),(3,3),(0,4),(-3,3),(-4,0),(-3,-3),(0,-4),(3,-3)]])
        opposite = np.minimum(flank[:4],flank[4:]).mean(0)
        low,high = np.percentile(sm[:,4:-4,4:-4],[15,88],axis=(1,2))
        scale = np.maximum(500,high-low)[:,None]
        value = (.78*np.clip((center-low[:,None])/scale,-.25,1.8)
                 -.22*np.clip((opposite-center)/scale,-.6,1.))
        value[~ok[:,i,j]] = 5.
        cost = np.zeros((*valid[sl].shape,len(shift)),np.float32)
        cost[rows,cols] = value
        room = np.minimum(z-extent[sl,0,None],extent[sl,1,None]-z)
        cost *= np.clip((room-1.6)/1.4,0.,1.)[:,:,None]
        for label,(penalty,weight,hide) in variants.items():
            local = cost.copy()
            if hide:
                local[:,abs(np.arange(len(z))-mid)%2==1] = 0.
                local *= 2.
            left = _follow(local[:,mid::-1],shift,penalty,weight)[:,::-1]
            right = _follow(local[:,mid:],shift,penalty,weight)
            delta = np.concatenate((left[:,:-1],right),axis=1)
            offset = ndi.gaussian_filter1d(delta,1.05,axis=1)
            offset *= np.minimum(1.,abs(z)/1.35)[None,:,None]
            offset *= np.clip(room/1.6,0.,1.)[:,:,None]
            results[label][sl] = ref[sl]+np.einsum('ntk,ntkj->ntj',offset,axes[sl,:,:2])
    return axes,results


def rays(n,phase=0.):
    theta = 2*np.pi*(np.arange(n)+phase)/n
    return np.column_stack((np.cos(theta),np.sin(theta)))


def evaluate(volume,path,axes,eval_mask):
    """Evaluate on interleaved depths at other radii and angles than the fitted costs."""
    i,j = np.where(eval_mask)
    spokes = rays(12,.5)
    offsets = np.vstack((.45*spokes[::2],1.6*spokes,2.7*spokes,3.8*spokes))
    values = sample(volume,path[i,j,None]+offsets@axes[i,j,:2])
    center = values[:,:6].mean(1)
    rim = values[:,6:].reshape(-1,3,12)
    near = rim[:,:2].mean(1)
    opposed = np.minimum(near[:,:6],near[:,6:]).mean(1)
    score = np.clip((opposed-center)/np.maximum(600.,center),-1.,2.)
    valid = np.isfinite(score)
    high = center>1.3*near.mean(1)
    return dict(n=int(valid.sum()),contrast=score[valid].mean(),bright=high[valid].mean(),
                central_intensity=center[valid].mean())


def _walls(profiles,valid):
    """Track a ridge radius per angle using a depth-continuity penalty."""
    smooth = ndi.gaussian_filter1d(profiles,.82,axis=-1,mode='nearest')
    ridge = smooth[...,3:-3]
    flanks = (smooth[...,:-6]+smooth[...,6:])*.5
    strength = np.clip((ridge-flanks)/np.maximum(flanks,700.),-.5,1.4)
    q = ndi.gaussian_filter1d(strength,.70,axis=2,mode='wrap')
    q *= valid[:,:,None,None]
    r = np.arange(3,profiles.shape[-1]-3)*.28
    n,m,h,k = q.shape
    acc = np.zeros((n,h,k),np.float32)
    link = np.zeros_like(q,dtype=np.int8)
    # A missing ridge can be bridged, but its support stays low.
    penalty = np.array([.22,.065,0.,.065,.22],np.float32)
    for j in range(m):
        pad = np.pad(acc,((0,0),(0,0),(2,2)),constant_values=-np.inf)
        trial = np.stack([pad[:,:,s:s+k] for s in range(5)],axis=-1)-penalty
        link[:,j] = trial.argmax(-1)-2
        acc = trial.max(-1)+q[:,j]-.014*(r-2.45)**2
    idx = np.empty((n,m,h),int)
    idx[:,-1] = acc.argmax(-1)
    for j in range(m-1,0,-1):
        idx[:,j-1] = idx[:,j]+np.take_along_axis(link[:,j],idx[:,j,:,None],axis=-1)[...,0]
    return r[idx],np.take_along_axis(strength,idx[...,None],axis=-1)[...,0]


def perimeter(volume,path,axes,valid):
    """Sample complete polar sections and keep the tracked walls for inspection."""
    spoke = rays(16)
    offsets = np.vstack((np.zeros((1,2)),(spoke[:,None]*np.arange(1,21)[None,:,None]*.28).reshape(-1,2)))
    out = []
    for start in range(0,len(path),40):
        sl = slice(start,start+40)
        i,j = np.where(valid[sl])
        values = sample(volume,path[sl][i,j,None]+offsets@axes[sl][i,j,:2])
        section = np.zeros((*valid[sl].shape,16,21),np.float32)
        section[i,j,:,0] = values[:,:1]
        section[i,j,:,1:] = values[:,1:].reshape(-1,16,20)
        mask = np.isfinite(section)
        rad,contrast = _walls(np.nan_to_num(section,nan=700.),valid[sl])
        usable = mask[...,:18].all(-1) & valid[sl,:,None]
        rad[~usable] = np.nan
        contrast[~usable] = np.nan
        out.append((rad,contrast,section))
    return [np.concatenate(v) for v in zip(*out)]


def barrier(volume,x,end,*,radius=5.,spacing=.36):
    """Minimum unavoidable peak in a cylinder, allowing a different endpoint.

    Propagate outward from the measured nucleus through overlapping planes.
    Every step can shift by one sample along either transverse axis. Track
    peak intensity separately from the integrated low-cost alternative path.
    """
    direction = unit(end-x)
    if (np.linalg.norm(direction,axis=1)<.9).any():
        raise ValueError('Nucleus coincides with the end of the search')
    d = np.linalg.norm(end-x,axis=1)
    z = np.arange(0.,d.max(),spacing)
    h = int(np.ceil(radius/spacing))
    axis = np.arange(-h,h+1)*spacing
    uv = np.stack(np.meshgrid(axis,axis,indexing='ij'),axis=-1).reshape(-1,2)
    m = len(axis)
    basis = _basis(direction)
    offsets = uv@basis
    length = np.linalg.norm(uv,axis=1)
    step = np.arange(-1,2)
    moves = (m*step[:,None]+step).ravel()
    result = []
    for lo in range(0,len(x),24):
        sl = slice(lo,lo+24)
        ok = z[None,:]<d[sl,None]-1.25
        i,j = np.where(ok)
        ref = x[sl,None]+direction[sl,None]*z[None,:,None]
        raw = sample(volume,ref[i,j,None]+offsets[sl][i])
        sm = ndi.gaussian_filter(np.nan_to_num(raw,nan=700.).reshape(-1,m,m),(0,.78,.78)).reshape(raw.shape)
        q10,q80 = np.percentile(sm[:,length<=radius],[12,83],axis=1)
        # A sheet can cover the entire search disk. Estimate the background
        # across nearby depths as well, so the sheet cannot normalize itself away.
        low = q10.copy()
        for row in np.unique(i):
            take = i==row
            window = np.lib.stride_tricks.sliding_window_view(np.pad(q10[take],6,mode='edge'),13)
            low[take] = np.minimum(low[take],np.median(window,axis=1))
        level = ((sm-low[:,None])/np.maximum(500.,q80-low)[:,None]).clip(0,3.)
        level[~np.isfinite(raw)] = 4.
        cost = np.zeros((*ok.shape,len(uv)),np.float32)
        cost[i,j] = level
        cost[:,:,length>radius] = 4.
        n = len(ok)
        peak = np.zeros_like(ok,dtype=float)
        best = np.full((n,m,m),np.inf,dtype=np.float32)
        best[:,h,h] = 0.
        acc = best.reshape(n,-1).copy()
        trace = np.zeros_like(cost,dtype=np.int8)
        # A soft trajectory can go around a thin flank. It cannot lower the
        # minimum peak reported by the separate min-max recursion.
        for k in range(1,len(z)):
            exposure = cost[:,k]
            best = np.maximum(ndi.minimum_filter(best,size=(1,3,3)),exposure.reshape(n,m,m))
            peak[:,k] = best.min((1,2))
            padded = np.pad(acc.reshape(n,m,m),((0,0),(1,1),(1,1)),constant_values=np.inf)
            options = np.stack([padded[:,a:a+m,b:b+m].reshape(n,-1)+.024*((a-1)**2+(b-1)**2)
                                for a in range(3) for b in range(3)],axis=-1)
            trace[:,k] = options.argmin(-1)
            acc = np.where(ok[:,k,None],options.min(-1)+np.maximum(exposure-.1,0.)**2+.005*length**2,acc)
        route = np.empty(ok.shape,int)
        route[:,-1] = acc.argmin(1)
        for k in range(len(z)-1,0,-1):
            delta = moves[trace[np.arange(n),k,route[:,k]]]
            route[:,k-1] = route[:,k]+np.where(ok[:,k],delta,0)
        shifted = ref+offsets[sl][np.arange(n)[:,None],route]
        strength = np.take_along_axis(cost,route[:,:,None],axis=-1)[...,0]
        result.append((peak,shifted,strength,ok))
    return dict(zip(('peak','path','exposure','valid'),[np.concatenate(v) for v in zip(*result)]),
                depth=z,direction=direction)


def common_sections(paths,valid,i,j,step=.45):
    """Align trajectories on the same physical planes before testing for a divider."""
    ends = np.stack([np.vstack((p[m][0],p[m][-1])) for p,m in zip(paths,valid)])
    axis = unit(np.diff(ends[i]+ends[j],axis=1)[:,0])
    # Positive depth here measures distance from the shared apical limit.
    lower = np.maximum((ends[i,0]*axis).sum(1),(ends[j,0]*axis).sum(1))
    upper = np.minimum((ends[i,1]*axis).sum(1),(ends[j,1]*axis).sum(1))
    depth = np.arange(0.,max(2.,(upper-lower).max()),step)
    levels = upper[:,None]-depth
    ok = levels>lower[:,None]+1.6
    cols = []
    for side in (i,j):
        line = []
        for r,k in enumerate(side):
            v = paths[k,valid[k]]
            h = v@axis[r]
            if np.any(np.diff(h)<=0.):
                ok[r] = False
                v = np.zeros((2,3))
                h = np.array([0.,1.])
            line.append(np.stack([np.interp(levels[r],h,u) for u in v.T],axis=1))
        cols.append(np.stack(line))
    return depth,axis,cols[0],cols[1],ok


def divider(volume,paths,valid,i,j):
    """Trace a continuous lateral crest between two cell centers, if present."""
    depth,axis,a,b,ok = common_sections(paths,valid,i,j)
    delta = b-a
    gap = np.linalg.norm(delta,axis=-1)
    ok &= (gap>1.65)&(gap<9.)&(depth>=1.35)
    tangent = unit(np.cross(axis[:,None],delta))
    x,y = np.where(ok)
    f = np.linspace(0.,1.,25)
    line = a[x,y,None]+delta[x,y,None]*f[None,:,None]
    xyz = line[:,:,None]+tangent[x,y,None,None,:]*np.array([-.52,0.,.52])[None,None,:,None]
    raw = sample(volume,xyz)
    curve = ndi.gaussian_filter1d(raw,.85,axis=1)
    base = np.maximum(curve[:,:3].mean(1),curve[:,-3:].mean(1))
    v = curve[:,5:20]
    scale = np.maximum(700.,base[:,None])
    prominence = (v-base[:,None])/scale
    flank = (curve[:,:15]+curve[:,10:])*.5
    strength = np.minimum(prominence,2.*(v-flank)/scale)
    score = np.zeros((*ok.shape,15),np.float32)
    score[x,y] = np.nan_to_num(np.median(strength,axis=-1),nan=0.).clip(0,1.3)
    # Penalize large jumps from one side to another to avoid unrelated spots.
    n,m,k = score.shape
    penalty = .040*(np.arange(k)[:,None]-np.arange(k))**2
    acc = np.zeros((n,k))
    back = np.empty(score.shape,np.int8)
    for h in range(m):
        option = acc[:,None,:]-penalty
        back[:,h] = option.argmax(2)
        acc = option.max(2)+score[:,h]-.008*abs(np.arange(k)-7)
    idx = np.empty((n,m),int)
    idx[:,-1] = acc.argmax(1)
    for h in range(m-1,0,-1):
        idx[:,h-1] = back[np.arange(n),h,idx[:,h]]
    crest = np.take_along_axis(score,idx[:,:,None],axis=-1)[...,0]
    points = a+delta*f[idx+5][:,:,None]
    return dict(depth=depth,valid=ok,crest=crest,points=points,gap=gap,first=a,second=b)


def divider_stats(depth,valid,crest,threshold=.17):
    """Allow one weak section per gap, count only locations supported by the TIFF."""
    hit = (crest>=threshold)&valid
    bridge = hit.copy()
    bridge[:,1:-1] |= hit[:,2:]&hit[:,:-2]&valid[:,1:-1]
    run = longest = close = joined = np.zeros(len(hit),int)
    step = depth[1]-depth[0]
    for z,h,b in zip(depth,hit.T,bridge.T):
        run = np.where(b,run+h,0)
        close = np.where(b,close+h*(z<5.),0)
        longest = np.maximum(longest,run)
        joined = np.maximum(joined,np.where(close*step>=1.8,run,0))
    last = (depth<5.)&valid
    return dict(visible_um=hit.sum(1)*step,continuous_um=longest*step,to_apex_um=joined*step,
                evaluable_um=valid.sum(1)*step,apical_support_um=(hit&last).sum(1)*step,
                apical_evaluable_um=last.sum(1)*step)
