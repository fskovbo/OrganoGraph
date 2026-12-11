"""Bounded depth-pattern transport using cached Bcat normal profiles only.

This estimates a local translation in surface coordinates, not cell identity.
No polygon segmentation, nucleus-to-patch assignment or global registration is
performed. Folded pixels are masked; sufficiently observed patches can still move.
"""
from dataclasses import dataclass, asdict
import numpy as np
import matplotlib.tri as mtri
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates, gaussian_filter


@dataclass(frozen=True)
class DriftParameters:
    target_depth_um: float = 4.
    layer_step_um: float = 2.
    layer_half_width_um: float = .5
    min_depth_difference_um: float = .5
    patch_radius_um: float = 5.
    pixel_um: float = .5
    max_step_um: float = 2.
    max_correction_um: float = 5.
    min_correction_um: float = .25
    min_correlation: float = .4
    min_peak_margin: float = .002
    alternative_separation_um: float = .75
    shift_penalty: float = .003
    min_gain: float = 0.  # Zero disables the separate improvement-over-zero gate.
    min_coverage: float = .60
    min_relative_texture: float = .015
    max_roundtrip_um: float = 1.5
    max_stability_um: float = 2.
    max_tangent_residual_um: float = 5.
    min_depth_jacobian: float = .05
    min_normal_alignment: float = .6
    min_separation_um: float = .4
    skip_duplicate_reassigned: bool = False

    def __post_init__(self):
        if any(not np.isfinite(v) or v<0 for v in asdict(self).values()):
            raise ValueError('Parameters must be finite and nonnegative')
        if min(self.pixel_um,self.layer_step_um,self.patch_radius_um,self.max_step_um)<=0:
            raise ValueError('Sampling scales must be positive')
        if self.max_correction_um<self.min_correction_um or self.patch_radius_um<=self.pixel_um:
            raise ValueError('Invalid correction or patch bounds')
        if not 0<self.min_coverage<=1 or not 0<=self.min_correlation<=1:
            raise ValueError('Invalid coverage or correlation')
        if self.min_normal_alignment>1:
            raise ValueError('Normal alignment must be at most one')
        if self.target_depth_um<1 or self.max_step_um<self.pixel_um:
            raise ValueError('Target band must be nonnegative and search must span at least one pixel')


def _basis(n):
    n=n/np.linalg.norm(n);a=np.eye(3)[np.argmin(abs(n))]
    u=np.cross(a,n);u/=np.linalg.norm(u)
    return np.column_stack([u,np.cross(n,u)])


def match_translation(source,target,center,p,radius=None):
    """Positive displacement moves a source pattern to its position in target.

    Search bounded physical translations, using masked normalized correlation.
    The best distinct alternative is compared outside a small peak neighbourhood.
    """
    radius=p.patch_radius_um if radius is None else radius
    q=np.arange(-int(radius/p.pixel_um),int(radius/p.pixel_um)+1)*p.pixel_um
    yy,xx=np.meshgrid(q,q,indexing='ij');grid=np.c_[xx.ravel(),yy.ravel()]+center
    shifts=np.arange(-int(p.max_step_um/p.pixel_um),int(p.max_step_um/p.pixel_um)+1)*p.pixel_um
    dy,dx=np.meshgrid(shifts,shifts,indexing='ij');delta=np.c_[dx.ravel(),dy.ravel()]
    def sample(im,xy):
        return map_coordinates(im,((xy/p.pixel_um)+(np.array(im.shape)[::-1]-1)/2).T[::-1],
                               order=1,mode='constant',cval=np.nan,prefilter=False)
    a=sample(source,grid)
    b=sample(target,(grid[None]+delta[:,None]).reshape(-1,2)).reshape(len(delta),-1)
    valid=np.isfinite(b)&np.isfinite(a)[None];count=valid.sum(axis=1)
    aa=np.where(valid,a,0.);bb=np.where(valid,b,0.)
    aa-=np.divide(aa.sum(axis=1),count,out=np.zeros(len(count)),where=count>0)[:,None]
    bb-=np.divide(bb.sum(axis=1),count,out=np.zeros(len(count)),where=count>0)[:,None]
    aa=np.where(valid,aa,0.);bb=np.where(valid,bb,0.)
    denom=np.sqrt((aa*aa).sum(axis=1)*(bb*bb).sum(axis=1))
    score=np.divide((aa*bb).sum(axis=1),denom,out=np.full(len(delta),-np.inf),where=denom>1e-8)
    score[count<p.min_coverage*len(a)]=-np.inf
    objective=score-p.shift_penalty*np.sum(delta**2,axis=1)/p.max_step_um**2
    objective[np.linalg.norm(delta,axis=1)>p.max_step_um+1e-8]=-np.inf
    k=int(objective.argmax());zero=np.argmin(np.sum(delta**2,axis=1))
    far=np.linalg.norm(delta-delta[k],axis=1)>=p.alternative_separation_um
    alternatives=objective[far & np.isfinite(objective)]
    margin=float(objective[k]-alternatives.max()) if np.isfinite(objective[k]) and len(alternatives) else 0.
    gain=float(score[k]-score[zero]) if np.isfinite(score[k]+score[zero]) else -np.inf
    return delta[k],dict(correlation=float(score[k]),margin=margin,gain=gain)


def _track(images,p,radius=None,reverse=False,start=None):
    point=np.zeros(2) if start is None else np.asarray(start).copy();scores=[]
    stack=images[::-1] if reverse else images
    for a,b in zip(stack[:-1],stack[1:]):
        delta,score=match_translation(a,b,point,p,radius);scores.append(score)
        if score['correlation']<p.min_correlation:return point,scores,'weak match'
        if score['margin']<p.min_peak_margin:return point,scores,'ambiguous direction'
        point+=delta
        if np.linalg.norm(point)>p.max_correction_um:return point,scores,'displacement limit'
    return point,scores,''


class _ProfileChart:
    def __init__(self,v,f,normals,face_tree,origin,normal,p):
        self.origin=origin;self.basis=_basis(normal)
        half=p.patch_radius_um+p.max_correction_um+p.max_step_um+1.
        ids=face_tree.query_ball_point(origin,half*np.sqrt(2)+1.)
        faces=f[ids];aligned=(normals[faces].mean(axis=1)@normal)>p.min_normal_alignment
        faces=faces[aligned]
        if len(faces)<3:raise ValueError('insufficient surface neighbourhood')
        self.ids,inv=np.unique(faces,return_inverse=True);tri=inv.reshape(-1,3)
        self.xyz=v[self.ids];self.normals=normals[self.ids]
        uv=(self.xyz-origin)@self.basis
        # Keep actual mesh triangles, never triangulate across a lumen or gap.
        cross=np.cross(np.c_[uv[tri[:,1]]-uv[tri[:,0]],np.zeros(len(tri))],
                       np.c_[uv[tri[:,2]]-uv[tri[:,0]],np.zeros(len(tri))])[:,2]
        tri=tri[cross>1e-8]
        self.tri=tri;self.uv=uv
        self.finder=mtri.Triangulation(uv[:,0],uv[:,1],tri).get_trifinder()
        t=uv[tri];self.inverse=np.linalg.inv(np.stack([t[:,1]-t[:,0],t[:,2]-t[:,0]],axis=-1))
        q=np.arange(-int(half/p.pixel_um),int(half/p.pixel_um)+1)*p.pixel_um
        yy,xx=np.meshgrid(q,q,indexing='ij');self.shape=xx.shape
        self.grid=np.c_[xx.ravel(),yy.ravel()]
        self.face,self.weights=self.locate(self.grid)

    def locate(self,xy):
        xy=np.atleast_2d(xy);face=np.asarray(self.finder(xy[:,0],xy[:,1]));safe=np.maximum(face,0)
        b=np.einsum('nij,nj->ni',self.inverse[safe],xy-self.uv[self.tri[safe,0]])
        return face,np.c_[1-b.sum(axis=1),b]

    def lift(self,xy):
        face,w=self.locate(xy);out=np.einsum('ni,nij->nj',w,self.xyz[self.tri[np.maximum(face,0)]])
        out[face<0]=np.nan
        return out

    def depth_valid(self,depth,p):
        """Mask locally folded/compressed samples instead of vetoing the chart."""
        uv=(self.xyz-depth*self.normals-self.origin)@self.basis;t=self.tri
        def det(x):
            a=x[t[:,1]]-x[t[:,0]];b=x[t[:,2]]-x[t[:,0]]
            return a[:,0]*b[:,1]-a[:,1]*b[:,0]
        regular=det(uv)/det(self.uv)>p.min_depth_jacobian
        return (self.face>=0)&regular[np.maximum(self.face,0)]

    def images(self,profiles,offsets,depths,p):
        images=[];texture=[];data=profiles[self.ids]
        core=np.all(abs(self.grid)<=p.patch_radius_um,axis=1)
        for k,d in enumerate(depths):
            # Final layer is exactly the same 3–5 µm band as the displayed field.
            width=1. if k==len(depths)-1 else p.layer_half_width_um
            lo=max(d-width,offsets[0]);hi=min(d+width,offsets[-1])
            t=np.r_[lo,offsets[(offsets>lo)&(offsets<hi)],hi]
            right=np.clip(np.searchsorted(offsets,t,side='right'),1,len(offsets)-1);left=right-1
            alpha=(t-offsets[left])/(offsets[right]-offsets[left])
            vals=data[:,left]*(1-alpha)+data[:,right]*alpha
            # Exact cached depths need only their own sample, not the next sample.
            vals[:,alpha==0]=data[:,left[alpha==0]];vals[:,alpha==1]=data[:,right[alpha==1]]
            band=np.sum((vals[:,:-1]+vals[:,1:])*.5*np.diff(t),axis=1)/(hi-lo)
            pixel=np.sum(band[self.tri[np.maximum(self.face,0)]]*self.weights,axis=1)
            geometry=self.depth_valid(d,p)
            if k==0 and geometry[core].mean()<p.min_coverage:
                return None,'insufficient valid depth geometry'
            pixel[~geometry]=np.nan;im=pixel.reshape(self.shape);valid=np.isfinite(im)
            # Only the initial template is fixed at the origin. Subsequent
            # overlap is checked at each candidate position by match_translation.
            if not valid.any() or (k==0 and valid.ravel()[core].mean()<p.min_coverage):
                return None,'missing depth signal'
            med=float(np.median(im[valid]));safe=np.where(valid,im,med)
            # Mild smoothing and subtraction of a broad background; NCC handles gain.
            smooth=gaussian_filter(safe,.4/p.pixel_um)
            high=smooth-gaussian_filter(safe,2./p.pixel_um)
            texture.append(float(np.std(high[valid])/max(abs(med),1.)))
            high[~valid]=np.nan;images.append(high)
        if min(texture)<p.min_relative_texture:return None,'weak texture'
        return np.array(images),''


def correct_nucleus_projections(mesh,profiles,offsets,normals,nuclei_xyz,projected_vertex_ids,
                                *,duplicate_reassigned=None,parameters=None):
    """Return proposed/applied local drift with an explicit abstention reason per nucleus."""
    p=parameters or DriftParameters();v=np.asarray(mesh.v);f=np.asarray(mesh.f)
    profiles=np.asarray(profiles);offsets=np.asarray(offsets);normals=np.asarray(normals)
    nuclei=np.asarray(nuclei_xyz);ids=np.asarray(projected_vertex_ids)
    if profiles.shape!=(len(v),len(offsets)) or normals.shape!=v.shape or nuclei.shape!=(len(ids),3):
        raise ValueError('Incompatible profile, mesh or nucleus arrays')
    if np.any(np.diff(offsets)<=0) or not np.isfinite(offsets).all() or np.any((ids < -1)|(ids>=len(v))):
        raise ValueError('Invalid depths or projected vertex IDs')
    n=len(ids);accepted=ids>=0;original=np.full((n,3),np.nan);original[accepted]=v[ids[accepted]]
    result=dict(original_xyz=original,corrected_xyz=original.copy(),changed=np.zeros(n,bool),
        displacement_um=np.zeros(n),candidate_uv_um=np.full((n,2),np.nan),depth_um=np.full(n,np.nan),
        min_correlation=np.full(n,np.nan),min_peak_margin=np.full(n,np.nan),roundtrip_um=np.full(n,np.nan),
        stability_um=np.full(n,np.nan),reason=np.full(n,'projection rejected',dtype='<U64'),
        path_xyz=np.full((n,9,3),np.nan))
    duplicate=np.zeros(n,bool) if duplicate_reassigned is None else np.asarray(duplicate_reassigned,bool)
    tree=cKDTree(v);face_tree=cKDTree(v[f].mean(axis=1))
    for i in np.flatnonzero(accepted):
        def stop(reason):result['reason'][i]=reason
        if duplicate[i] and p.skip_duplicate_reassigned:stop('duplicate-resolution shift retained');continue
        origin=original[i];neighbors=tree.query_ball_point(origin,3.)
        normal=normals[neighbors].mean(axis=0);normal/=np.linalg.norm(normal)
        depth=float((origin-nuclei[i])@normal);result['depth_um'][i]=depth
        if depth<offsets[0] or depth>offsets[-1]:stop('nucleus outside cached depth');continue
        if abs(depth-p.target_depth_um)<=p.min_depth_difference_um:stop('already near target layer');continue
        if np.linalg.norm((nuclei[i]-origin)+depth*normal)>p.max_tangent_residual_um:
            stop('projection direction uncertain');continue
        depths=np.linspace(depth,p.target_depth_um,int(np.ceil(abs(depth-p.target_depth_um)/p.layer_step_um))+1)
        try:
            chart=_ProfileChart(v,f,normals,face_tree,origin,normal,p)
            images,reason=chart.images(profiles,offsets,depths,p)
            if reason:stop(reason);continue
            delta,scores,reason=_track(images,p);result['candidate_uv_um'][i]=delta
            result['min_correlation'][i]=min(s['correlation'] for s in scores)
            result['min_peak_margin'][i]=min(s['margin'] for s in scores)
            if reason:stop(reason);continue
            if np.linalg.norm(delta)<p.min_correction_um:stop('negligible drift');continue
            if p.min_gain>0 and np.mean([s['gain'] for s in scores])<p.min_gain:
                stop('insufficient improvement');continue
            back,_,reason=_track(images,p,reverse=True,start=delta)
            result['roundtrip_um'][i]=np.linalg.norm(back)
            if reason or np.linalg.norm(back)>p.max_roundtrip_um:stop('inconsistent return path');continue
            other,_,reason=_track(images,p,radius=p.patch_radius_um-1.)
            result['stability_um'][i]=np.linalg.norm(other-delta)
            if reason or np.linalg.norm(other-delta)>p.max_stability_um:stop('sensitive to patch size');continue
            point=chart.lift(delta)[0];path=chart.lift(np.linspace([0,0],delta,9))
            shift=np.linalg.norm(point-origin)
            if not np.isfinite(path).all() or shift>p.max_correction_um:stop('surface displacement limit');continue
            result['corrected_xyz'][i]=point;result['changed'][i]=True;result['displacement_um'][i]=shift
            result['path_xyz'][i]=path;stop('accepted')
        except (ValueError,RuntimeError,np.linalg.LinAlgError):stop('unreliable local surface chart')
    # Flag newly introduced near-collisions; do not resolve them by pushing
    # nuclei elsewhere or imposing a one-nucleus-per-cell rule.
    rows=np.flatnonzero(accepted)
    while len(rows)>1:
        pairs=cKDTree(result['corrected_xyz'][rows]).query_pairs(p.min_separation_um)
        reject=set()
        for a,b in pairs:
            i,j=rows[a],rows[b]
            if np.linalg.norm(result['corrected_xyz'][i]-result['corrected_xyz'][j]) < .5*np.linalg.norm(original[i]-original[j]):
                reject.update(k for k in (i,j) if result['changed'][k])
        for i in reject:
            result['changed'][i]=False;result['corrected_xyz'][i]=original[i]
            result['displacement_um'][i]=0.;result['path_xyz'][i]=np.nan
            result['reason'][i]='new nucleus collision'
        if not reject:break
    return result
