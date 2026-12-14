"""Local Bcat sections and constrained nucleus trajectories, independent of polygons."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from .membrane_tracking import _basis


@dataclass(frozen=True)
class PathParameters:
    pixel_um: float = .35
    half_window_um: float = 10.5
    max_interior_um: float = 3.
    wall_margin_um: float = 1.05
    max_side_um: float = 1.6
    max_path_um: float = 1.5
    max_polish_um: float = 1.2
    max_shift_um: float = 10.
    min_support: float = .5
    min_gain: float = .045

    def __post_init__(self):
        if not (0 < self.pixel_um <= .5 and self.half_window_um >= 8. and 0 < self.min_support <= 1
                and min(self.max_interior_um,self.wall_margin_um,self.max_side_um,self.max_path_um,
                        self.max_polish_um,self.max_shift_um,self.min_gain)>0):
            raise ValueError('Invalid spatial limits or minimum support')


def directions(count):
    a = np.arange(count)*(2*np.pi/count)
    return np.column_stack((np.cos(a),np.sin(a)))


RAYS = directions(24)
RADII = np.arange(0.,7.51,.25)
SPOKES = RAYS[:,None]*RADII[:,None]


def frame(mesh, normals, tree, vertex):
    ids = tree.query_ball_point(mesh.v[vertex],3.)
    n = normals[ids].mean(axis=0)
    n /= np.linalg.norm(n)
    return np.vstack((_basis(n[None])[0],n))


def sections(volume, origin, axes, depth, target, p):
    """Tangent planes pass through the measured nucleus and the target layer.

    Positions are in microns relative to the nucleus. Reject other labels and
    avoid smearing their intensity into the local dynamic range.
    """
    half = int(np.ceil(p.half_window_um/p.pixel_um))
    axis = np.arange(-half,half+1)*p.pixel_um
    xy = np.stack(np.meshgrid(axis,axis),axis=-1)
    levels = np.linspace(depth,target,max(2,int(np.ceil(abs(depth-target)/.5))+1))
    centers = origin+(depth-levels[:,None])*axes[2]
    points = centers[:,None,None,:]+xy @ axes[:2]
    voxel = (points-np.asarray(volume['origin_xyz']))/np.asarray(volume['spacing_zyx'])[::-1]
    coord = np.moveaxis(voxel[...,::-1],-1,0)
    measured = map_coordinates(volume['labels'],coord,order=0,cval=0)==volume['label_id']
    signal = map_coordinates(volume['image'],coord,order=1,output=np.float32,cval=0.)
    # Smooth within each layer only. Propagate missing measurements as NaNs.
    sigma = (0.,.28/p.pixel_um,.28/p.pixel_um)
    smooth = gaussian_filter(signal*measured,sigma)/gaussian_filter(measured.astype('f'),sigma).clip(.01)
    smooth[~measured] = np.nan
    inside = (xy**2).sum(axis=2)<=7.**2
    visible = np.isfinite(smooth[:,inside]).mean(axis=1)>.55
    if not visible.all():
        return None
    low,high = np.nanpercentile(smooth[:,inside],[10,90],axis=1)
    field = (smooth-low[:,None,None])/np.maximum(high-low,600.)[:,None,None]
    return field.clip(0.,1.5), levels


def sample(image, uv, pixel):
    """Bilinear samples at (u,v) in one plane or a batch of paths, last axis = depth."""
    coords = np.moveaxis(uv[...,::-1],-1,0)/pixel+(image.shape[-1]-1)/2
    if image.ndim==3:
        if uv.shape[-2]!=len(image):
            raise ValueError('Each path must have one sample per plane')
        # Index planes separately from spatial interpolation to avoid NaNs
        # leaking from a different layer with zero interpolation weight.
        rows = np.arange(len(image))
        coords[0] += rows*image.shape[1]
        bad = np.max(abs(uv),axis=-1)>pixel*(image.shape[1]-1)/2
        values = map_coordinates(image.reshape(-1,image.shape[-1]),coords,order=1,cval=np.nan)
        values[bad] = np.nan
        return values
    return map_coordinates(image,coords,order=1,cval=np.nan)


def _radius_fit(image, center, pixel):
    """Estimate a local cell center from the first supported peak on opposite rays."""
    profile = sample(image,center+SPOKES,pixel)
    peak = profile[:,4:-4]
    prom = peak-np.maximum(profile[:,:-8],profile[:,8:])
    good = ((peak>=.47) & (prom>.15) & (peak>=profile[:,3:-5]) & (peak>profile[:,5:-3]))
    j = good.argmax(axis=1)
    weight = np.where(good.any(axis=1),prom[np.arange(len(j)),j].clip(0,1),0.)
    r = RADII[j+4]
    pairs = np.sqrt(weight[:12]*weight[12:])
    axis = RAYS[:12]
    d = .5*(r[:12]-r[12:])
    mass = pairs.sum()
    gram = (axis.T*pairs) @ axis
    # Multiple rays through just one pair of parallel walls are insufficient.
    support = np.clip(np.linalg.eigvalsh(gram)[0]/.65,0.,1.)*min(1.,mass/2.)
    w = pairs
    for _ in range(2):
        shift = np.linalg.solve((axis.T*w) @ axis+.1*np.eye(2), (axis.T*w) @ d)
        w = pairs/np.maximum(1.,np.abs(axis @ shift-d)/.7)
    return shift, support, np.where(weight>0.,r,np.nan)


def interior_track(field, prior, p):
    """Follow a moving center between opposing walls while retaining the nuclear seed."""
    path = np.zeros_like(prior)
    support = np.zeros(len(field))
    radii = np.full((len(field),len(RAYS)),np.nan)
    center = np.zeros(2)
    for k,image in enumerate(field):
        if k:
            center += prior[k]-prior[k-1]
        shift,q,radii[k] = _radius_fit(image,center,p.pixel_um)
        support[k] = q
        # Exclude an abrupt jump to a different cell, even at a strong peak.
        center += q*.72*shift/max(1.,np.linalg.norm(shift)/1.1)
        if k:
            path[k] = center
    return path, support, radii


def trace_wall(field, path, p):
    """Follow a near-endpoint ridge back to the nucleus in a transverse section.

    Return the axis pointing to the nuclear side and signed wall locations
    in the nucleus frame. Require a bright ridge with two dimmer flanks and
    evidence that it is continuous along the wall and through depth.
    """
    axes = RAYS[:12]
    tangents = np.column_stack((-axes[:,1],axes[:,0]))
    offsets = np.arange(-1.,1.01,.25)
    cross = np.array([-1.25,0.,1.25])
    along = np.array([-.8,0.,.8])
    grid = (path[-1]+axes[:,None,None,None,:]*(offsets[:,None]+cross)[None,:,:,None,None]
            +tangents[:,None,None,None,:]*along[None,None,None,:,None])
    def scores(samples):
        mid = samples[...,1,:]
        height = mid.mean(axis=-1)
        prom = height-np.maximum(samples[...,0,:].mean(axis=-1),samples[...,2,:].mean(axis=-1))
        return np.where((height>=.48)&(mid.min(axis=-1)>.22),prom,-1.)
    score = scores(sample(field[-1],grid,p.pixel_um))-.12*abs(offsets)
    i,j = np.unravel_index(np.argmax(score),score.shape)
    if score[i,j]<.18:
        return None
    axis,along_axis = axes[i],tangents[i]
    pos = np.full(len(field),np.nan)
    pos[-1] = path[-1] @ axis+offsets[j]
    good = np.zeros(len(field),bool)
    good[-1] = True
    template = axis*cross[:,None,None]+along_axis*along[:,None]
    for k in range(len(field)-2,-1,-1):
        guess = pos[k+1]+(path[k]-path[k+1]) @ axis
        trial = (guess+offsets[:,None,None,None])*axis+(path[k] @ along_axis)*along_axis
        evidence = scores(sample(field[k],trial+template,p.pixel_um))
        j = np.argmax(evidence-.32*offsets**2)
        good[k] = evidence[j]>=.16 and abs(offsets[j])<=.75
        pos[k] = guess+(offsets[j] if good[k] else 0.)
        if not good[k] and not good[k+1]:
            return None
    if not good[0] or good.mean()<.78 or abs(pos[0])<.6:
        return None
    sign = -np.sign(pos[0])
    return sign*axis,sign*pos,good.mean()


def path_costs(field, paths, prior, pixel, wall=None):
    """Penalize sustained bright exposure and peaks traversed between dark flanks."""
    signal = sample(field,paths,pixel)
    covered = np.isfinite(signal).all(axis=1)
    signal = np.nan_to_num(signal,nan=1.5)
    exposure = np.maximum(0.,signal-.32)
    left = np.minimum.accumulate(signal,axis=1)
    right = np.minimum.accumulate(signal[:,::-1],axis=1)[:,::-1]
    peaks = np.minimum(signal-left,signal-right)
    crossing = np.minimum(peaks,exposure).max(axis=1)
    if wall is not None:
        axis,pos,_ = wall
        margin = paths @ axis-pos
        crossing = np.maximum(crossing,np.clip(-margin.min(axis=1),0.,1.))
    bend = np.diff(paths,n=2,axis=1)
    curvature = np.linalg.norm(bend,axis=2).sum(axis=1)
    departure = ((paths-prior)**2).sum(axis=2).mean(axis=1)
    length = np.linalg.norm(np.diff(paths,axis=1),axis=2).sum(axis=1)
    score = (.85*crossing+.65*exposure.mean(axis=1)+.26*exposure.max(axis=1)
             +.09*curvature+.055*departure+.025*length)
    return np.where(covered,score,np.inf),crossing,exposure.mean(axis=1)


STAGES = ('raw','depth_affine','extended','interior','sided','paths','polish')


class Surface:
    """Map tangent directions to continuous positions on the local mesh sheet."""
    def __init__(self, mesh, normals, contrast, distance):
        import igl
        self.v = np.asarray(mesh.v,float)
        self.f = mesh.f.astype(np.int64)
        self.normals = normals
        self.values = np.column_stack((contrast,distance))
        self.tree = cKDTree(mesh.v)
        self.tri = igl.AABB()
        self.tri.init(self.v,self.f)

    def lift(self, uv, origin, axes, depth, raw, p):
        import igl
        points = origin+depth*axes[2]+uv @ axes[:2]
        # Correct the tangential drift of a nearest-triangle projection.
        for _ in range(3):
            _,face,q = self.tri.squared_distance(self.v,self.f,points)
            error = uv-(q-origin) @ axes[:2].T
            points = q+error @ axes[:2]
        corners = self.f[face]
        bary = igl.barycentric_coordinates(q,*(self.v[i] for i in corners.T))
        measured = np.einsum('ij,ijk->ik',bary,self.values[corners])
        valid = ((np.linalg.norm(error,axis=1)<.08) & (np.linalg.norm(q-raw,axis=1)<=p.max_shift_um)
                 & (self.normals[corners].mean(axis=1) @ axes[2]>.75)
                 & (abs((q-raw) @ axes[2])<2.5) & np.isfinite(measured).all(axis=1))
        return q,valid,measured


def _ring(radius):
    return np.vstack((np.zeros((1,2)),radius*.5*RAYS[::3],radius*RAYS[::2]))


def refine(field, xyz, origin, axes, depth, target, surface, p, motion_confidence=0.):
    """Cumulative changes in a nucleus-centered chart. Never consult polygon membership."""
    t = np.linspace(0.,1.,len(field))[:,None]
    raw = xyz['raw']
    tracks = {key:t*((pt-origin) @ axes[:2].T) for key,pt in xyz.items()}
    prior = tracks['extended']
    interval = abs(depth-(raw-origin) @ axes[2])  # residual of the local frame
    if interval>.05:
        raise ValueError('Nuclear depth and section normal disagree')
    step_limit = max(1.5*abs(depth-target)/(len(field)-1),np.linalg.norm(prior[1]))+.025
    def plausible(curve):
        return (np.linalg.norm(np.diff(curve,axis=-2),axis=-1)<=step_limit).all(axis=-1)
    follow, support, radii = interior_track(field,prior,p)
    quality = np.mean(support)
    usable = quality>=p.min_support and np.mean(support[-3:])>.35
    notes = {}
    def retain(key, previous, reason):
        xyz[key],tracks[key] = xyz[previous],tracks[previous]
        notes[key] = reason

    def lift(uv):
        return surface.lift(uv,origin,axes,depth,raw,p)

    def apply(key,points,curves,index,reason):
        xyz[key] = points[index]
        # Use the actual lifted point for the final lateral coordinates.
        curve = curves[index]
        tracks[key] = curve+t*((points[index]-origin) @ axes[:2].T-curve[-1])
        notes[key] = reason

    retain('interior','extended','weak radial support' if not usable else 'center retained')
    if usable:
        blend = np.clip(.25+.7*quality,0.,.9)
        smooth = gaussian_filter(follow-prior,(.85,0))
        candidate = prior+blend*(smooth-(1.-t)*smooth[0])
        q,ok,_ = lift(candidate[-1:])
        shift = np.linalg.norm(q[0]-xyz['extended'])
        if (ok[0] and .2<shift<=p.max_interior_um and plausible(candidate)
                and np.isfinite(sample(field,candidate,p.pixel_um)).all()):
            apply('interior',q,candidate[None],0,'tracked interior')

    path = tracks['interior']
    wall = trace_wall(field,path,p)
    retain('sided','interior','no continuous wall')
    if wall is not None:
        axis,pos,_ = wall
        correction = np.maximum(0.,p.wall_margin_um-(path @ axis-pos))
        correction *= np.minimum(1.,t[:,0]*3.)
        proposal = path+gaussian_filter(correction,.7)[:,None]*axis
        proposal[0] = 0.
        proposal[-1] = path[-1]+correction[-1]*axis
        q,ok,_ = lift(proposal[-1:])
        notes['sided'] = 'side retained' if correction[-1]<.15 else 'side change rejected'
        if (ok[0] and correction[-1]>=.15 and np.linalg.norm(q[0]-xyz['interior'])<=p.max_side_um
                and plausible(proposal) and np.isfinite(sample(field,proposal,p.pixel_um)).all()):
            apply('sided',q,proposal[None],0,'nuclear side')

    path = tracks['sided']
    retain('paths','sided','path retained')
    # Test straight and curved alternatives, including a bend with unchanged
    # endpoints. Competing paths always pass through the same actual nucleus.
    ring = _ring(p.max_path_um)
    ends = path[-1]+ring
    proposals = np.concatenate((path+t*ring[:,None],t*ends[:,None],
                                path+4.*t*(1.-t)*ring[1:,None]*.65))
    q,valid,_ = lift(proposals[:,-1])
    q[np.linalg.norm(proposals[:,-1]-path[-1],axis=1)<1.e-6] = xyz['sided']
    cost,crossing,exposure = path_costs(field,proposals,prior,p.pixel_um,wall)
    valid &= plausible(proposals) & (np.linalg.norm(q-xyz['sided'],axis=1)<=p.max_path_um+1.e-6)
    if wall is not None:
        axis,pos,_ = wall
        valid &= proposals[:,-1] @ axis-pos[-1]>=.45
    objective = cost+.065*np.sum((proposals[:,-1]-path[-1])**2,axis=1)
    j = np.argmin(np.where(valid,objective,np.inf))
    if (np.isfinite(cost[0]) and valid[j] and objective[j]+p.min_gain<cost[0]
            and crossing[j]<=crossing[0]+.03):
        apply('paths',q,proposals,j,'lower path cost')

    retain('polish','paths','endpoint retained')
    path = tracks['paths']
    # Final preference for weak projected signal and higher membrane clearance.
    # Require supporting 3D evidence. Avoid crossing even a short bright ridge.
    if usable or wall is not None:
        ring = _ring(p.max_polish_um)
        curves = path+t*ring[:,None]
        uv = curves[:,-1]
        q,valid,values = lift(uv)
        cost,crossing,_ = path_costs(field,curves,prior,p.pixel_um,wall)
        step = np.linalg.norm(q-xyz['paths'],axis=1)
        valid &= (step<=p.max_polish_um+1.e-6) & (step>.15) & plausible(curves)
        valid &= (cost<=cost[0]+.05) & (crossing<=crossing[0]+.025)
        if wall is not None:
            axis,pos,_ = wall
            valid &= (uv @ axis-pos[-1]>=.5)
        elif usable:
            valid &= np.linalg.norm(uv-follow[-1],axis=1)<=np.linalg.norm(path[-1]-follow[-1])+.35
        mid = path[-1]+np.array([.25,.5,.75])[:,None]*ring[:,None]
        _,ok,probe = lift(mid.reshape(-1,2))
        valid &= ok.reshape(len(ring),3).all(axis=1)
        valid &= probe[:,0].reshape(len(ring),3).max(axis=1)<=max(.55,values[0,0]+.04)
        # A reliable tilt estimate resists purely photometric displacement.
        penalty = (.36*values[:,0].clip(0,1.3)-.14*values[:,1].clip(0,1.7)
                   +(.11+.06*motion_confidence)*step**2+.32*cost)
        j = np.argmin(np.where(valid,penalty,np.inf))
        if valid[j] and values[0,0]>.25 and penalty[j]+p.min_gain<penalty[0]:
            apply('polish',q,curves,j,'interior preference')
    costs,crossings,exposures = path_costs(field,np.stack([tracks[m] for m in STAGES]),prior,p.pixel_um,wall)
    return dict(xyz=xyz,tracks=tracks,support=support,radii=radii,wall=wall,notes=notes,
                costs=costs,crossings=crossings,exposures=exposures)
