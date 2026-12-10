"""Expanded, exploratory crypt geometry descriptors; compact FEATURES is unchanged.

s=0 is the deepest projected point, s=1 the fitted opening plane. This is a
geometry-derived depth coordinate, not HKS distance or centerline arc length.
Cross-sections are optionally reoriented once using a cubic centroid trajectory.
"""
from dataclasses import dataclass, asdict
from functools import lru_cache
from time import perf_counter
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import dijkstra
from scipy.interpolate import PchipInterpolator
from .morphometrics import FEATURES, mesh_morphometrics, _simple_loop, _opening_cap
from .patches import surface_moments, triangle_areas, vertex_areas
from .datatypes import SurfacePatch
from .tilts import opening_frame
from .basis import CapBasis
from .radial_representation import directions_from_cap

DESCRIPTORS={k:dict(group=v[0],definition=v[2],units='length' if k=='transverse_rms_size' else 'ratio') for k,v in FEATURES.items()}
DESCRIPTORS.update({
 'opening_aspect_ratio':dict(group='opening',definition='Minor/major semiaxis of the filled projected opening moment ellipse',units='ratio'),
 'opening_nonplanarity':dict(group='opening',definition='Arclength RMS rim distance to its plane / area-equivalent opening radius',units='ratio'),
 'depth_to_opening_diameter':dict(group='proportions',definition='Maximum inward projected depth / opening diameter',units='ratio'),
 'body_to_opening_radius':dict(group='profile',definition='Maximum interior section radius, s in [0.1,0.9], / opening radius',units='ratio'),
 'body_to_neck_band_radius':dict(group='profile',definition='Maximum interior radius / mean radii at s=0.8 and 0.9',units='ratio'),
 'widest_position_s':dict(group='profile',definition='Position of maximum sampled radius, including opening; 0=deep, 1=opening',units='fraction'),
 'radius_one_third_to_opening':dict(group='profile',definition='R(s=1/3) / R(opening); one third FROM DEEP END',units='ratio'),
 'radius_one_third_to_two_thirds':dict(group='profile',definition='R(s=1/3) / R(s=2/3)',units='ratio'),
 'section_aspect_ratio_median':dict(group='sections',definition='Median minor/major moment-ellipse ratio over s=0.1,...,0.9',units='ratio'),
 'section_aspect_ratio_sd':dict(group='sections',definition='Population SD of section aspect ratio over s=0.1,...,0.9',units='ratio'),
 'lateral_offset_relative':dict(group='asymmetry',definition='Membrane area centroid offset from opening-normal axis / projected depth',units='ratio'),
 'centroid_bending_relative':dict(group='bending',definition='RMS deviation of cubic INITIAL parallel-section centroid trajectory from endpoint chord / depth, s in [0.1,0.9]',units='ratio'),
 'centroid_tortuosity_excess':dict(group='bending',definition='Cubic INITIAL parallel-section centroid trajectory length / endpoint chord - 1, s in [0.1,0.9]; centerline PROXY',units='ratio'),
 'surface_roughness_relative':dict(group='roughness',definition='Area-weighted RMS norm of (I-S)^2 X / membrane RMS size, S=(M+ell^2 L)^-1 M',units='ratio'),
 'curvature_roughness_relative':dict(group='roughness',definition='Membrane RMS size times area-weighted RMS of (I-S)^2 H; analytic radial H',units='ratio'),
})


@dataclass(frozen=True)
class DescriptorConfig:
    rings:int=24
    sectors:int=96
    profile_steps:int=9
    refine_sections:bool=False
    smoothing_length_relative:float=.2
    rim_taper_length_relative:float=.6

    def __post_init__(self):
        if self.rings<8 or self.sectors<16 or self.profile_steps<5:raise ValueError('Insufficient geometry resolution')
        if not 0<self.smoothing_length_relative<1 or self.rim_taper_length_relative<=0:raise ValueError('Invalid smoothing lengths')


def polygon_moments(xy,*,check_simple=True):
    """Exact filled-polygon moments; invariant to winding and edge subdivision."""
    p=np.asarray(xy,float);origin=p.mean(0);scale=np.max(np.linalg.norm(p-origin,axis=1))
    if len(p)<3 or scale<=0 or not np.isfinite(p).all():raise ValueError('Degenerate section polygon')
    x=(p-origin)/scale;y=np.roll(x,-1,axis=0)
    if check_simple and not _simple_loop(x):raise ValueError('Projected polygon crosses or touches itself')
    cross=x[:,0]*y[:,1]-x[:,1]*y[:,0];area=cross.sum()/2
    if abs(area)<1e-12:raise ValueError('Section has negligible area')
    center=((x+y)*cross[:,None]).sum(0)/(6*area)
    xx=((x[:,0]**2+x[:,0]*y[:,0]+y[:,0]**2)*cross).sum()/(12*area)
    yy=((x[:,1]**2+x[:,1]*y[:,1]+y[:,1]**2)*cross).sum()/(12*area)
    xy2=((2*x[:,0]*x[:,1]+x[:,0]*y[:,1]+y[:,0]*x[:,1]+2*y[:,0]*y[:,1])*cross).sum()/(24*area)
    covariance=np.array([[xx,xy2],[xy2,yy]])-np.outer(center,center)
    ev=np.linalg.eigvalsh(covariance)
    if ev[0]<=0:raise ValueError('Section covariance is degenerate')
    return dict(area=abs(area)*scale**2,center=origin+scale*center,
                aspect_ratio=float(np.sqrt(ev[0]/ev[1])),covariance=covariance*scale**2)


class SectionTopology:
    def __init__(self,faces,*,cap_face_start=None):
        f=np.asarray(faces,int)
        edges=np.sort(np.stack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]],axis=1),axis=2)
        self.edges,inverse=np.unique(edges.reshape(-1,2),axis=0,return_inverse=True)
        self.face_edges=inverse.reshape(-1,3)
        self.cap_faces=np.zeros(len(f),bool) if cap_face_start is None else np.arange(len(f))>=cap_face_start

    def section(self,vertices,point,normal,scale):
        """One closed loop required; multiple/open loops are explicit failures."""
        v=np.asarray(vertices);normal=np.asarray(normal)/np.linalg.norm(normal)
        signed=(v-point)@normal
        # Resolve exact vertex/plane contacts consistently, far below mesh precision.
        if np.min(abs(signed))<1e-10*scale:
            point=np.asarray(point)+normal*(1.731e-9*scale);signed=(v-point)@normal
        crossing=(signed[self.edges[:,0]]>0)!=(signed[self.edges[:,1]]>0)
        face_cross=crossing[self.face_edges];counts=face_cross.sum(1)
        if not np.any(counts==2):raise ValueError('No section contour')
        segments=np.sort(np.where(face_cross[counts==2],self.face_edges[counts==2],len(self.edges)),axis=1)[:,:2]
        nodes,degree=np.unique(segments,return_counts=True)
        if np.any(degree!=2):raise ValueError('Section reaches the open boundary')
        lookup=np.full(len(self.edges),-1,int);lookup[nodes]=np.arange(len(nodes))
        order=np.argsort(segments.ravel(),kind='stable')
        neighbors=lookup[segments[:,::-1].ravel()[order]].reshape(-1,2)
        loop=[0];previous=-1;current=0
        for _ in range(len(nodes)):
            a,b=neighbors[current];nxt=int(a if a!=previous else b)
            if nxt==0:break
            loop.append(nxt);previous,current=current,nxt
        if len(loop)!=len(nodes) or nxt!=0:raise ValueError('Multiple section contours')
        edges=self.edges[nodes[np.asarray(loop)]]
        t=signed[edges[:,0]]/(signed[edges[:,0]]-signed[edges[:,1]])
        xyz=v[edges[:,0]]+t[:,None]*(v[edges[:,1]]-v[edges[:,0]])
        # Per-face segment lengths give an audit of the artificial cap's share.
        edge_ids=self.edges[segments]
        st=signed[edge_ids[:,:,0]]/(signed[edge_ids[:,:,0]]-signed[edge_ids[:,:,1]])
        segment_points=v[edge_ids[:,:,0]]+st[:,:,None]*(v[edge_ids[:,:,1]]-v[edge_ids[:,:,0]])
        lengths=np.linalg.norm(segment_points[:,1]-segment_points[:,0],axis=1)
        closure_fraction=float(lengths[self.cap_faces[counts==2]].sum()/lengths.sum())
        axis=np.eye(3)[np.argmin(abs(normal))];u=np.cross(normal,axis);u/=np.linalg.norm(u);w=np.cross(normal,u)
        xy=np.column_stack([(xyz-point)@u,(xyz-point)@w])
        m=polygon_moments(xy,check_simple=False)
        return dict(radius=np.sqrt(m['area']/np.pi),aspect_ratio=m['aspect_ratio'],closure_fraction=closure_fraction,
                    center=point+m['center'][0]*u+m['center'][1]*w,normal=normal,vertices=xyz)


def _trajectory(s,centers):
    # Degree three is a smooth summary of section centers, not a skeleton fit.
    return np.polynomial.polynomial.polyfit(s,centers,3)


def closed_measurement_mesh(vertices,faces,boundary):
    """Virtual closure identical to compact volume; original membrane is untouched."""
    v=np.asarray(vertices);f=np.asarray(faces);b=np.asarray(boundary)
    _,center,scale=surface_moments(v,f);rim=(v[b]-center)/scale
    cap,_,method=_opening_cap(rim)
    if method=='arclength_centroid_fan':
        vv=np.vstack([v,cap[0,0]*scale+center])
        ff=np.vstack([f,np.column_stack([np.full(len(b),len(v)),b,np.roll(b,-1)])])
    else:
        distances=np.sum((cap.reshape(-1,3)[:,None]-rim[None])**2,axis=2)
        ids=np.argmin(distances,axis=1)
        if distances[np.arange(len(ids)),ids].max()>1e-18:raise ValueError('Could not index virtual closure vertices')
        vv=v;ff=np.vstack([f,b[ids].reshape(-1,3)])
    return vv,ff,method


def measure_profiles(vertices,frame,depth,radius,topology,config):
    s=np.unique(np.round(np.r_[np.linspace(.1,.9,config.profile_steps),1/3,2/3,.8,.9],12))
    inward=-frame.normal;results=[];errors=[]
    for value in s:
        point=frame.center+inward*((1-value)*depth)
        try:results.append(topology.section(vertices,point,inward,depth));errors.append('')
        except ValueError as exc:results.append(None);errors.append(str(exc))
    original=[None if r is None else dict(r) for r in results]
    if config.refine_sections and all(r is not None for r in results):
        centers=np.array([r['center'] for r in results]);p=_trajectory(s,centers)
        tangent=np.polynomial.polynomial.polyval(s,np.polynomial.polynomial.polyder(p)).T
        for i,value in enumerate(s):
            local=tangent[i]/np.linalg.norm(tangent[i])
            if local@inward<0:local=-local
            # Respect the measured opening orientation. A fixed smooth transition
            # avoids cutting across the rim when the body leans relative to it.
            t=float(np.clip((.9-value)/.4,0,1));blend=t*t*(3-2*t)
            normal=(1-blend)*inward+blend*local
            try:results[i]=topology.section(vertices,centers[i],normal,depth)
            except ValueError as exc:results[i]=None;errors[i]='Refined: '+str(exc)
    rows=[]
    for value,r,old,error in zip(s,results,original,errors):
        row=dict(s=float(value),radius=np.nan,aspect_ratio=np.nan,initial_radius=np.nan,closure_fraction=np.nan,
                 initial_cx=np.nan,initial_cy=np.nan,initial_cz=np.nan,
                 cx=np.nan,cy=np.nan,cz=np.nan,tilt_degrees=np.nan,depth_drift_relative=np.nan,status='failed' if r is None else 'ok',error=error)
        if old is not None:row.update(initial_radius=old['radius'],initial_cx=old['center'][0],initial_cy=old['center'][1],initial_cz=old['center'][2])
        if r is not None:
            row.update(radius=r['radius'],aspect_ratio=r['aspect_ratio'],closure_fraction=r['closure_fraction'],cx=r['center'][0],cy=r['center'][1],cz=r['center'][2],
                tilt_degrees=float(np.degrees(np.arccos(np.clip(abs(r['normal']@inward),0,1)))),
                depth_drift_relative=float(((r['center']-frame.center)@inward)/depth-(1-value)))
        rows.append(row)
    values={k:np.nan for k in DESCRIPTORS if DESCRIPTORS[k]['group'] in ['profile','sections','bending']}
    audit=dict(profile_success_fraction=float(np.mean([r is not None for r in results])),profile_error='; '.join(sorted(set(e for e in errors if e))))
    def at(value):
        i=int(np.argmin(abs(s-value)));return results[i]
    a,b=at(1/3),at(2/3)
    if a is not None:values['radius_one_third_to_opening']=float(a['radius']/radius)
    if a is not None and b is not None:values['radius_one_third_to_two_thirds']=float(a['radius']/b['radius'])
    # No silently selecting the convenient subset for maxima/bending descriptors.
    if all(r is not None for r in results):
        radii=np.array([r['radius'] for r in results]);centers=np.array([r['center'] for r in results])
        values['body_to_opening_radius']=float(radii.max()/radius)
        values['body_to_neck_band_radius']=float(radii.max()/np.mean([at(.8)['radius'],at(.9)['radius']]))
        all_s=np.r_[s,1.];all_r=np.r_[radii,radius];peak=int(np.argmax(all_r))
        # Broad numerical ties are displayed at their midpoint with an interval audit.
        ties=np.isclose(all_r,all_r.max(),rtol=1e-7,atol=1e-12*radius)
        values['widest_position_s']=float(all_s[ties].mean())
        grid=np.linspace(.1,1.,181);smooth=PchipInterpolator(all_s,all_r)(grid);near=grid[smooth>=.99*all_r.max()]
        audit.update(widest_region_s_low=float(near.min()),widest_region_s_high=float(near.max()),
                     profile_closure_max_fraction=max(r['closure_fraction'] for r in rows),
                     profile_closure_mean_fraction=float(np.mean([r['closure_fraction'] for r in rows])),
                     body_peak_closure_fraction=results[int(np.argmax(radii))]['closure_fraction'],
                     max_section_tilt_degrees=max(r['tilt_degrees'] for r in rows),
                     max_section_depth_drift_relative=max(abs(r['depth_drift_relative']) for r in rows))
        # Uniform grid summaries avoid overweighting the extra 1/3,2/3 samples.
        uniform=[int(np.argmin(abs(s-v))) for v in np.linspace(.1,.9,config.profile_steps)]
        aspects=np.array([r['aspect_ratio'] for r in results])[uniform]
        values['section_aspect_ratio_median']=float(np.median(aspects));values['section_aspect_ratio_sd']=float(aspects.std())
        # Orientation changes can move refined centers even for a straight lean.
        # Bending is therefore measured on the original parallel-section centers.
        p=_trajectory(s,np.array([r['center'] for r in original]));t=np.linspace(.1,.9,101);curve=np.polynomial.polynomial.polyval(t,p).T
        chord=curve[-1]-curve[0];length=np.linalg.norm(chord)
        if length>1e-8*depth:
            line=curve[0]+((t-.1)/.8)[:,None]*chord
            values['centroid_bending_relative']=float(np.sqrt(np.mean(np.sum((curve-line)**2,axis=1)))/depth)
            values['centroid_tortuosity_excess']=float(max(0,np.linalg.norm(np.diff(curve,axis=0),axis=1).sum()/length-1))
        else:audit['profile_error']='Degenerate centroid trajectory chord'
    return values,audit,rows


def intrinsic_roughness(vertices,faces,boundary,rms,config,mean_curvature=None):
    """Two-pass intrinsic high-pass; a physical length scale ell=0.2 RMS by default.

    Positive semidefinite cotangent FEM stiffness, lumped area mass, natural
    boundary condition. Geodesic rim taper (0.6 RMS) and zero pole weight reduce
    boundary/pole sensitivity. Broad curvature is suppressed, not eliminated.
    """
    v=np.asarray(vertices);f=np.asarray(faces);n=len(v);mass=vertex_areas(v,f)
    tri=v[f];area2=2*triangle_areas(v,f)
    if np.any(mass<=0) or np.any(area2<=0):raise ValueError('Degenerate mesh for roughness')
    edge_parts=[];weight_parts=[]
    for k in range(3):
        i,j=(k+1)%3,(k+2)%3
        cot=np.einsum('ij,ij->i',tri[:,i]-tri[:,k],tri[:,j]-tri[:,k])/area2
        edge_parts.append(f[:,[i,j]]);weight_parts.append(cot/2)
    edges=np.vstack(edge_parts);w=np.concatenate(weight_parts)
    row=np.r_[edges[:,0],edges[:,1]];col=np.r_[edges[:,1],edges[:,0]]
    off=coo_matrix((np.r_[-w,-w],(row,col)),shape=(n,n)).tocsr()
    stiffness=off+diags(-np.asarray(off.sum(1)).ravel())
    ell=config.smoothing_length_relative*rms
    factor=splu((diags(mass)+ell**2*stiffness).tocsc())
    fields=v if mean_curvature is None else np.column_stack([v,mean_curvature])
    smoothed=factor.solve(mass[:,None]*fields);twice=factor.solve(mass[:,None]*smoothed)
    residual=fields-2*smoothed+twice
    unique=np.unique(np.sort(edges,axis=1),axis=0);dist=np.linalg.norm(v[unique[:,0]]-v[unique[:,1]],axis=1)
    graph=coo_matrix((np.r_[dist,dist],(np.r_[unique[:,0],unique[:,1]],np.r_[unique[:,1],unique[:,0]])),shape=(n,n)).tocsr()
    rim_distance=dijkstra(graph,directed=False,indices=boundary,min_only=True)
    taper=np.minimum(rim_distance/(config.rim_taper_length_relative*rms),1.)
    weights=mass*np.sin(np.pi*taper/2)**2
    # The radial mesh's first vertex is the angular pole; analytic H has no
    # guaranteed direction-independent limit there. It is not integrated.
    weights[0]=0
    if weights.sum()<=0:raise ValueError('No weighted surface interior')
    weights/=weights.sum()
    result=dict(surface_roughness_relative=float(np.sqrt(weights@np.sum(residual[:,:3]**2,axis=1))/rms),curvature_roughness_relative=np.nan)
    if mean_curvature is not None:result['curvature_roughness_relative']=float(rms*np.sqrt(weights@residual[:,3]**2))
    return result,dict(roughness_length=ell,roughness_rim_taper_length=config.rim_taper_length_relative*rms)


def mesh_shape_descriptors(vertices,faces,boundary,*,config=None,topology=None,mean_curvature=None,roughness=True):
    config=DescriptorConfig() if config is None else config;start=perf_counter();timing={}
    old,audit=mesh_morphometrics(vertices,faces,boundary)
    values={k:np.nan for k in DESCRIPTORS};values.update(old)
    timing['compact_ms']=(perf_counter()-start)*1000;tick=perf_counter()
    patch=SurfacePatch(np.asarray(vertices),np.asarray(faces),np.arange(len(vertices)),np.arange(len(faces)),np.asarray(boundary),np.array([],int))
    profile=[]
    try:
        frame=opening_frame(patch);xy=np.column_stack([(vertices[boundary]-frame.center)@frame.u,(vertices[boundary]-frame.center)@frame.v])
        opening=polygon_moments(xy);radius=np.sqrt(opening['area']/np.pi)
        height=(vertices-frame.center)@(-frame.normal);depth=float(height.max())
        if depth<=1e-8*radius:raise ValueError('No measurable projected depth')
        _,centroid,rms=surface_moments(vertices,faces);offset=centroid-frame.center
        values.update(opening_aspect_ratio=opening['aspect_ratio'],opening_nonplanarity=frame.plane_rms/radius,
            depth_to_opening_diameter=depth/(2*radius),lateral_offset_relative=float(np.linalg.norm(offset-(offset@frame.normal)*frame.normal)/depth))
        audit.update(projected_depth=depth,opening_radius=radius,opening_error='',opening_center=frame.center.tolist(),inward_normal=(-frame.normal).tolist())
        timing['opening_ms']=(perf_counter()-tick)*1000;tick=perf_counter()
        closed_vertices,closed_faces,closure_method=closed_measurement_mesh(vertices,faces,boundary)
        if topology is None or len(topology.face_edges)!=len(closed_faces):topology=SectionTopology(closed_faces,cap_face_start=len(faces))
        measured,info,profile=measure_profiles(closed_vertices,frame,depth,radius,topology,config);values.update(measured);audit.update(info)
        audit['profile_closure_method']=closure_method
        timing['profiles_ms']=(perf_counter()-tick)*1000
    except ValueError as exc:
        audit['opening_error']=str(exc);timing.setdefault('opening_ms',(perf_counter()-tick)*1000);timing.setdefault('profiles_ms',0.)
    tick=perf_counter()
    if roughness:
        try:
            measured,info=intrinsic_roughness(vertices,faces,boundary,audit['rms_radius'],config,mean_curvature);values.update(measured);audit.update(info);audit['roughness_error']=''
        except (ValueError,RuntimeError) as exc:audit['roughness_error']=str(exc)
    timing['roughness_filter_ms']=(perf_counter()-tick)*1000
    audit['timing_ms']=timing;audit['s_definition']='s=1-projected_depth/maximum_depth; 0=deep, 1=opening; no HKS tip/coordinate'
    return values,audit,profile


class RadialShapeMeasurements:
    """Reusable fixed-resolution geometry/derivative setup; no learning inputs."""
    def __init__(self,degree=16,opening_order=8,config=None):
        import torch
        from .radial_curvature import RadialCurvature
        self.config=DescriptorConfig() if config is None else config
        self.degree,self.opening_order=degree,opening_order;basis=CapBasis.build(degree)
        self.q,self.faces=basis.reference_mesh(self.config.rings,self.config.sectors)
        self.matrix=basis.evaluate(self.q);self.boundary=np.arange(len(self.q)-self.config.sectors,len(self.q))
        fan=np.column_stack([np.full(len(self.boundary),len(self.q)),self.boundary,np.roll(self.boundary,-1)])
        self.topology=SectionTopology(np.vstack([self.faces,fan]),cap_face_start=len(self.faces))
        self.curvature=RadialCurvature(degree,opening_order,1.,theta_phi=self.q[1:]).double().eval()

    def measure(self,rep):
        import torch
        if rep.degree!=self.degree or len(rep.opening_coefficients)!=2*self.opening_order+1:raise ValueError('Representation basis differs from measurement operator')
        start=perf_counter()
        vertices=rep.frame.scale*np.exp(self.matrix@rep.coefficients)[:,None]*directions_from_cap(self.q,rep.opening_coefficients)
        decode_ms=(perf_counter()-start)*1000;tick=perf_counter()
        p=np.r_[rep.coefficients,rep.opening_coefficients,np.log(rep.frame.scale)]
        with torch.no_grad():field=self.curvature(torch.from_numpy(p).double())
        if not bool(field['valid'].all()):raise ValueError('Invalid analytic curvature')
        h=field['mean'].numpy();h=np.r_[h[:self.config.sectors].mean(),h]
        curvature_ms=(perf_counter()-tick)*1000
        values,audit,profile=mesh_shape_descriptors(vertices,self.faces,self.boundary,config=self.config,topology=self.topology,mean_curvature=h)
        audit['timing_ms'].update(decode_ms=decode_ms,analytic_curvature_ms=curvature_ms,total_compute_ms=(perf_counter()-start)*1000)
        return values,audit,profile
