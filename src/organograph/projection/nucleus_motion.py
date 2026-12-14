"""Estimate nucleus displacements using only transverse motion of tracked membranes."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import dijkstra

from .adaptive import _ridge_response
from .membrane_tracking import _basis
from .tracked_bands import coherent_velocity


@dataclass(frozen=True)
class MotionParameters:
    radius_um: float = 7.
    check_radius_um: float = 5.
    huber: float = .22
    translation_penalty: float = .012
    deformation_penalty: float = .055
    min_confidence: float = .2
    max_shift_um: float = 10.
    min_shift_um: float = .25
    max_return_um: float = 1.5
    max_sensitivity_um: float = 2.
    max_residual_um: float = 5.

    def __post_init__(self):
        if not (0 < self.check_radius_um < self.radius_um and 0 <= self.min_confidence < 1
                and 0 <= self.min_shift_um < self.max_shift_um and
                0 < self.translation_penalty <= self.deformation_penalty
                and min(self.max_return_um, self.max_sensitivity_um, self.max_residual_um, self.huber) > 0):
            raise ValueError('Invalid motion parameters')


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def membrane_observations(surface, normals, profiles, offsets, model, paths, flow, settings, contrast):
    """Row 0 describes the optimized tracks. Subsequent rows are adjacent slab pairs.

    Each observation contains the transverse unit axis, signed speed per inward
    µm and weight. Ignore motion parallel to the membrane, even on a good track.
    """
    dz = settings['layer_um']
    centers = flow['centers']
    if not (dz == .5 and np.allclose(np.diff(centers), dz) and np.allclose(np.diff(offsets), .25)):
        raise ValueError('Expected notebook 11 half-micron tracking and 0.25 µm profiles')
    start = model['start'] + dz/2
    first = np.rint((start-centers[0])/dz).astype(int)
    if not np.allclose(centers[first], start):
        raise ValueError('Track depth mismatch')
    valid = paths['step_valid']
    np.testing.assert_allclose(paths['centers_um'][valid.any(axis=1),0], start[valid.any(axis=1)])
    obs = np.zeros((1+len(centers),len(start),5), np.float32)
    # First gradient is measured at the actual starting vertex. Project the
    # whole tracked trajectory onto this axis, so sign flips cannot cancel it.
    rows = np.arange(len(start))
    axis = flow['across'][first,rows]
    delta = np.diff(paths['tangent_offset_xyz_um'], axis=1)/dz
    speeds = np.where(valid, _dot(delta,axis[:,None]), 0.)
    q = np.where(valid,paths['quality'][:,1:],0.)
    mass = q.sum(axis=1).clip(1.e-6)
    speed = (q*speeds).sum(axis=1)/mass
    spread = (q*(speeds-speed[:,None])**2).sum(axis=1)/mass
    weight = (mass/valid.sum(axis=1).clip(1)) * (1.-flow['rank'][first,rows])
    weight *= np.clip((contrast-.12)/.65,0.,1.) * np.exp(-spread/.35**2)
    weight *= ~model['isolated'] & valid.any(axis=1)
    obs[0] = np.column_stack((axis, speed, weight))
    obs[~np.isfinite(obs).all(axis=2)] = 0.
    obs[1:] = layer_observations(surface,normals,profiles,offsets,flow,settings)
    return obs


def layer_observations(surface, normals, profiles, offsets, flow, settings):
    """Transverse motion and ridge support for each adjacent pair of slabs."""
    centers = flow['centers']
    obs = np.zeros((len(centers),len(normals),5),np.float32)
    # Depth-resolved weights use the actual slab at that depth, even where
    # the optimal surface projection ended several microns earlier.
    j = np.searchsorted(offsets, centers)
    slabs = (profiles[:,j-1] + 2.*profiles[:,j] + profiles[:,j+1])*.25
    peaks = _ridge_response(surface, normals, slabs, 1.5)
    prominence = np.clip(peaks/np.maximum(slabs*.32,100.),0.,1.)
    for k in range(len(centers)):
        u = coherent_velocity(surface, normals, flow, k, settings['coherence'])
        ok = (u[:,6]>0) & (u[:,3]>=settings['min_texture']) & (u[:,4]<=settings['max_loss'])
        axis = flow['across'][k]
        weight = ok*u[:,5]*(1.-flow['rank'][k])*prominence[:,k]
        obs[k] = np.column_stack((axis, _dot(axis,u[:,:3]), weight))
    obs[~np.isfinite(obs).all(axis=2)] = 0.
    return obs


def fit_motion(axis, speed, offset, weights, affine, p):
    """Batched Huber regression in orthonormal local frames. Offsets in µm."""
    design = axis
    if affine:
        gradients = (axis[...,None]*offset[:,:,None,:]/p.radius_um).reshape(*speed.shape,4)
        design = np.concatenate((axis,gradients),axis=2)
    penalty = np.full(design.shape[2],p.deformation_penalty)
    penalty[:2] = p.translation_penalty
    mass = weights.sum(axis=1).clip(1.e-9)
    w = weights
    for _ in range(3):
        at = (design*w[...,None]).transpose(0,2,1)
        normal = at @ design + mass[:,None,None]*np.diag(penalty)
        coef = np.linalg.solve(normal,at @ speed[...,None])
        error = np.abs((design @ coef)[...,0]-speed)
        w = weights*np.minimum(1.,p.huber/np.maximum(error,1.e-9))
    # A single orientation cannot constrain translation along the wall.
    gram = (w[...,None]*axis).transpose(0,2,1) @ axis
    eigen = np.linalg.eigvalsh(gram)
    diversity = 2*eigen[:,0].clip(0.)/np.maximum(eigen.sum(axis=1),1.e-9)
    effective = w.sum(axis=1)**2/np.maximum(_dot(w,w),1.e-9)
    residual = (weights*np.minimum(error,.8)).sum(axis=1)/mass
    score = np.minimum(diversity/.5,1.)*np.minimum(effective/10.,1.)*np.minimum(mass/2.5,1.)
    score *= np.exp(-(residual/.38)**2)
    return coef[:,:2,0],score,diversity,residual


class SurfaceMotion:
    """Continuous triangle positions, local frames and connected wall neighborhoods."""

    def __init__(self, surface, normals, observations, centers, parameters=None):
        import igl
        self.p = parameters or MotionParameters()
        self.surface = surface
        self.v = surface.v
        self.f = surface.f.astype(np.int64)
        self.n = normals
        self.obs = observations
        self.depths = np.r_[centers,centers[-1]+.5]
        if (observations.shape!=(len(self.depths),len(self.v),5)
                or not np.allclose(np.diff(self.depths),.5)):
            raise ValueError('Incompatible depth grid or observations')
        self.tree = cKDTree(self.v)
        self.tri = igl.AABB()
        self.tri.init(self.v,self.f)
        self.neighbors = {}

    def _balls(self, ids):
        # Grow support on the surface graph. The extra margin lets the kernel
        # follow a continuous position between vertices without snapping to one.
        missing = np.array(sorted(set(ids)-self.neighbors.keys()),int)
        for start in range(0,len(missing),48):
            batch = missing[start:start+48]
            dist = dijkstra(self.surface.graph, indices=batch, limit=1.2*self.p.radius_um+1.)
            for i, d in zip(batch,dist):
                self.neighbors[i] = np.flatnonzero(np.isfinite(d))
        lengths = np.array([len(self.neighbors[i]) for i in ids])
        mask = np.arange(lengths.max())[None,:]<lengths[:,None]
        j = np.zeros(mask.shape,int)
        j[mask] = np.concatenate([self.neighbors[i] for i in ids])
        return j,mask

    def estimate(self, xyz, level, affine):
        """Refit both radii at the current position. Return velocity and diagnostics."""
        if len(xyz)>64:
            chunks = [self.estimate(xyz[i:i+64],level[i:i+64],affine) for i in range(0,len(xyz),64)]
            return tuple(np.concatenate(a) for a in zip(*chunks))
        ids = self.tree.query(xyz)[1]
        j,mask = self._balls(ids)
        basis = _basis(self.n[ids])
        delta = self.v[j]-xyz[:,None]
        d2 = _dot(delta,delta)
        obs = self.obs[level[:,None],j]
        align = _dot(self.n[j],self.n[ids,None])
        offset = delta @ basis.transpose(0,2,1)
        axis = obs[:,:,:3] @ basis.transpose(0,2,1)
        axis /= np.linalg.norm(axis,axis=2,keepdims=True).clip(1.e-8)
        mass = self.surface.area[j]*obs[:,:,4]*mask*np.clip((align-.7)/.25,0.,1.)
        def fit(radius):
            weights = mass*np.maximum(1.-d2/radius**2,0.)**2
            return fit_motion(axis,obs[:,:,3],offset,weights,affine,self.p)
        u,quality,diversity,residual = fit(self.p.radius_um)
        check,small,_,_ = fit(self.p.check_radius_um)
        # Sparse inner rings carry little information about radius sensitivity.
        difference = (u-check)*np.minimum(small[:,None]/.25,1.)
        quality *= .8+.2*np.minimum(small/.25,1.)
        return (_dot(u[:,None],basis.transpose(0,2,1)),quality,diversity,residual,
                np.linalg.norm(difference,axis=1))

    def _advance(self, xyz, velocity, step):
        # Project each small tangent step to a triangle, retaining sub-vertex motion.
        ids = self.tree.query(xyz)[1]
        n = self.n[ids]
        velocity = velocity-_dot(velocity,n)[:,None]*n
        trial = xyz+step[:,None]*velocity
        dist2,_,point = self.tri.squared_distance(self.v,self.f,trial)
        new = self.tree.query(point)[1]
        valid = (dist2 < .4**2) & (_dot(n,self.n[new])>.8)
        valid &= np.array([b in self.neighbors[a] for a,b in zip(ids,new)])
        return np.where(valid[:,None],point,xyz),valid

    def trace(self, xyz, first, last, affine, layered):
        """Follow actual slab intervals in either direction, including partial ends."""
        pos = xyz.copy()
        path = [pos.copy()]
        total = np.zeros((len(pos),4))
        good = np.ones(len(pos),bool)
        current = first.copy()
        previous = np.zeros_like(pos)
        variation = np.zeros(len(pos))
        length = np.abs(last-first).clip(1.e-9)
        if not layered:
            fixed = self.estimate(pos,np.zeros(len(pos),int),affine)
        for _ in range(int(np.ceil(length.max()/.5))+2):
            i = np.flatnonzero(np.abs(last-current)>1.e-7)
            if not len(i):
                break
            if layered:
                outward = last[i]<current[i]
                level = np.searchsorted(self.depths,current[i],side='right')
                level[outward] = np.searchsorted(self.depths,current[i][outward],side='left')
                edge = self.depths[level-outward.astype(int)]
                step = np.where(outward,np.maximum(last[i],edge),np.minimum(last[i],edge))-current[i]
                velocity,q,div,res,diff = self.estimate(pos[i],level,affine)
                # Unsupported intervals contribute no shift, and count against coverage.
                velocity *= np.minimum(q[:,None]/.25,1.)
                if len(path)>1:
                    variation[i] += np.linalg.norm(velocity-previous[i],axis=1)*abs(step)
                previous[i] = velocity
            else:
                velocity,q,div,res,diff = (a[i] for a in fixed)
                step = np.clip(last[i]-current[i],-.5,.5)
                self._balls(self.tree.query(pos[i])[1])
            total[i] += np.column_stack((q,div,res,diff))*np.abs(step[:,None])
            pos[i],ok = self._advance(pos[i],velocity,step)
            good[i] &= ok
            current[i] += step
            path.append(pos.copy())
        if not np.allclose(current,last):
            raise RuntimeError('Depth integration did not reach the requested layer')
        avg = total[:,:3]/length[:,None]
        avg[:,0] *= np.exp(-(variation/length/.55)**2)
        return np.stack(path,axis=1),avg,total[:,3],good


    def project(self, original, depth, target, tangent_residual, *, affine, layered):
        """Correct independent nuclei, keeping invalid rows and rejected proposals intact."""
        p = self.p
        valid = np.isfinite(original).all(axis=1)
        first = np.clip(depth,*self.depths[[0,-1]]) if layered else depth
        reason = np.select([~valid, ~np.isfinite(depth) | (depth<0),
                            tangent_residual>p.max_residual_um, np.abs(first-target)<.25],
                           ['no projection','outside surface','uncertain normal','near target'],
                           default='candidate').astype('<U36')
        rows = np.flatnonzero(reason=='candidate')
        result = dict(xyz=original.copy(), reason=reason, target_um=target,
                      initial_um=first, confidence=np.zeros(len(original)))
        for key in ('return_um','sensitivity_um','diversity','residual','proposal_um'):
            result[key] = np.full(len(original),np.nan)
        if not len(rows):
            return result
        x, start, end = original[rows],first[rows],target[rows]
        path, scores, sensitivity, good = self.trace(x,start,end,affine,layered)
        back, reverse, _, ok = self.trace(path[:,-1],end,start,affine,layered)
        error = np.linalg.norm(back[:,-1]-x,axis=1)
        shift = np.linalg.norm(path[:,-1]-x,axis=1)
        quality = np.sqrt(scores[:,0]*reverse[:,0])
        quality *= np.exp(-.5*((error/p.max_return_um)**2+(sensitivity/p.max_sensitivity_um)**2))
        quality *= np.exp(-np.abs(depth[rows]-first[rows])/6.)
        quality[~good | ~ok] = 0.
        for key,value in dict(confidence=quality,return_um=error,sensitivity_um=sensitivity,
                              diversity=scores[:,1],residual=scores[:,2],proposal_um=shift).items():
            result[key][rows] = value
        # Scale every increment, including any reversals. Stopping partway
        # along a curved path can make a weak correction larger or reverse it.
        scale = np.minimum(quality/.75,1.)
        point = x.copy()
        for delta in np.diff(path,axis=1).transpose(1,0,2):
            trial = point+scale[:,None]*delta
            _,_,point = self.tri.squared_distance(self.v,self.f,trial)
        # Tiny steps can accumulate projection error, so also bound the
        # attenuated net displacement by the original proposal.
        applied = np.linalg.norm(point-x,axis=1)
        good &= (applied<=shift+.05) & (_dot(point-x,path[:,-1]-x)>=-1.e-8)
        reason[rows] = np.select(
            [~good | ~ok, (shift>p.max_shift_um) | (applied>p.max_shift_um),
             error>p.max_return_um,sensitivity>p.max_sensitivity_um,
             quality<p.min_confidence,applied<p.min_shift_um],
            ['unreliable surface step','shift limit','inconsistent return','radius sensitive',
             'weak evidence','negligible shift'],default='accepted')
        take = reason[rows]=='accepted'
        result['xyz'][rows[take]] = point[take]
        return result
