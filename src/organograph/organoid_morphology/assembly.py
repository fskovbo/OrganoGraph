"""Coefficient-only reconstruction around decoded crypt openings.

The host villus owns the shared rim. A documented local crypt collar joins it;
its displacement and all resulting mesh defects remain measured, never hidden.
"""
import json
import numpy as np
from scipy.spatial import ConvexHull
from organograph.crypt_morphology.radial_representation import RadialFrame, RadialRepresentation, reconstruct_radial
from .villus import VillusRepresentation, fibonacci_sphere, reconstruct_villus, surface_normals
from .partition import topology


def inside_polygon(points, loop):
    """Even–odd planar inclusion; callers avoid querying boundary vertices."""
    p, a = np.asarray(points), np.asarray(loop); b = np.roll(a, -1, axis=0)
    inside = np.zeros(len(p), bool)
    for start in range(0, len(p), 2048):
        x = p[start:start+2048, 0, None]; y = p[start:start+2048, 1, None]
        crosses = (a[:,1] > y) != (b[:,1] > y)
        dx = b[:,0]-a[:,0]; dy = b[:,1]-a[:,1]
        where_x = a[:,0]+np.divide((y-a[:,1])*dx, dy, out=np.zeros_like(y-a[:,1]), where=dy!=0)
        inside[start:start+2048] = np.sum(crosses & (x < where_x), axis=1)%2 == 1
    return inside


def _check_segments(loops):
    a = np.concatenate(loops); b = np.concatenate([np.roll(x,-1,axis=0) for x in loops])
    from scipy.spatial import cKDTree
    if cKDTree(a).query_pairs(1e-12*max(np.linalg.norm(np.ptp(a,axis=0)),1.)):
        raise ValueError('Opening contours have duplicate or touching vertices')
    edges = b-a; scale = np.linalg.norm(np.ptp(a,axis=0)); tolerance = 1e-12*scale**2
    if np.any(np.linalg.norm(edges,axis=1)<1e-10*scale): raise ValueError('Degenerate projected opening edge')
    def cross(x,y): return x[...,0]*y[...,1]-x[...,1]*y[...,0]
    for i in range(len(a)):
        j = np.arange(i+1,len(a))
        shared = ((np.linalg.norm(a[j]-a[i],axis=1)<1e-10*scale) |
                  (np.linalg.norm(b[j]-a[i],axis=1)<1e-10*scale) |
                  (np.linalg.norm(a[j]-b[i],axis=1)<1e-10*scale) |
                  (np.linalg.norm(b[j]-b[i],axis=1)<1e-10*scale))
        u,v = cross(edges[i],a[j]-a[i]),cross(edges[i],b[j]-a[i])
        s,t = cross(edges[j],a[i]-a[j]),cross(edges[j],b[i]-a[j])
        hit = ((u>tolerance)&(v<-tolerance)|(v>tolerance)&(u<-tolerance)) & ((s>tolerance)&(t<-tolerance)|(t>tolerance)&(s<-tolerance))
        if np.any(hit & ~shared): raise ValueError('Opening contours cross in the spherical domain')



def _opening_chart(loops):
    centers = [x.mean(0)/np.linalg.norm(x.mean(0)) for x in loops]
    sizes = [np.mean(np.arccos(np.clip(x@c,-1,1))) for x,c in zip(loops,centers)]
    outer = int(np.argmax(sizes)); pole=centers[outer]
    axis=np.eye(3)[np.argmin(abs(pole))]; u=np.cross(axis,pole);u/=np.linalg.norm(u)
    frame=np.column_stack([u,np.cross(pole,u),pole])
    def project(d):
        q=d@frame
        if np.any(1-q[:,2]<1e-10): raise ValueError('Sampling point coincides with stereographic pole')
        return q[:,:2]/(1-q[:,2,None])
    xy=[project(x) for x in loops];_check_segments(xy)
    for i,x in enumerate(xy):
        if i!=outer and not inside_polygon(x,xy[outer]).all(): raise ValueError('Opening outside exterior stereographic rim')
        for j,y in enumerate(xy):
            if i!=j and j!=outer and inside_polygon(x,y).any(): raise ValueError('Overlapping or nested openings')
    return frame,xy,outer


def observed_direction_mask(directions, loops):
    """Angular observed-villus mask; holes are not measured targets."""
    loops=[np.asarray(x)/np.linalg.norm(x,axis=1)[:,None] for x in loops]
    frame,xy,outer=_opening_chart(loops)
    d=np.asarray(directions);d=d/np.linalg.norm(d,axis=1)[:,None]
    q=d@frame;valid=(1-q[:,2])>1e-8;projected=q[valid,:2]/(1-q[valid,2,None])
    keep=inside_polygon(projected,xy[outer])
    for i,x in enumerate(xy):
        if i!=outer:keep &= ~inside_polygon(projected,x)
    result=np.zeros(len(d),bool);result[valid]=keep
    return result

def sphere_with_openings(loops, *, n_points=4096):
    """Fresh spherical triangulation constrained by supplied angular rim loops.

    Stereographic projection places its pole inside the largest opening. Triangle
    meshes the resulting bounded polygon with holes. No source mesh is needed.
    Boundary vertices are retained in the caller's loop order for exact welding.
    """
    import triangle
    loops = [np.asarray(x,float)/np.linalg.norm(x,axis=1)[:,None] for x in loops]
    if not loops:
        d=fibonacci_sphere(n_points);f=ConvexHull(d).simplices.copy()
        flip=np.einsum('ij,ij->i',np.cross(d[f[:,1]]-d[f[:,0]],d[f[:,2]]-d[f[:,0]]),d[f].mean(1))<0
        f[flip]=f[flip][:,[0,2,1]]
        return d,f,[]
    frame,xy,outer=_opening_chart(loops)
    def project(d):
        q=d@frame
        return q[:,:2]/(1-q[:,2,None])
    pole=frame[:,2]
    d=fibonacci_sphere(n_points)
    d=d[(1-d@pole)>1e-8];grid=project(d)
    keep=inside_polygon(grid,xy[outer])
    for i,x in enumerate(xy):
        if i!=outer:keep &= ~inside_polygon(grid,x)
    vertices=np.concatenate(xy+[grid[keep]])
    offsets=np.r_[0,np.cumsum([len(x) for x in xy])]
    boundaries=[np.arange(a,b) for a,b in zip(offsets[:-1],offsets[1:])]
    segments=np.concatenate([np.column_stack([x,np.roll(x,-1)]) for x in boundaries])
    holes=[]
    for i,x in enumerate(xy):
        if i==outer:continue
        ids=np.arange(len(x));inside=triangle.triangulate(dict(vertices=x,segments=np.column_stack([ids,np.roll(ids,-1)])),'pQY')
        triangles=inside['vertices'][inside['triangles']]
        edge1,edge2=triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]
        areas=abs(edge1[:,0]*edge2[:,1]-edge1[:,1]*edge2[:,0])
        holes.append(triangles[np.argmax(areas)].mean(0))
    spec=dict(vertices=vertices,segments=segments)
    if holes:spec['holes']=np.asarray(holes)
    mesh=triangle.triangulate(spec,'pQY')
    q=mesh['vertices'];r2=np.sum(q*q,axis=1)
    directions=np.column_stack([2*q[:,0],2*q[:,1],r2-1])/(r2[:,None]+1)
    directions=directions@frame.T
    if not np.allclose(directions[:offsets[-1]],np.concatenate(loops),atol=1e-10):raise ValueError('Mesher changed shared rim coordinates')
    f=mesh['triangles'].astype(int)
    # Stereographic inverse reverses planar orientation.
    if np.einsum('ij,ij->i',np.cross(directions[f[:,1]]-directions[f[:,0]],directions[f[:,2]]-directions[f[:,0]]),directions[f].mean(1)).mean()<0:
        f=f[:,[0,2,1]]
    audit=topology(directions,f)
    if len(audit['loops'])!=len(loops) or audit['euler']!=2-len(loops) or audit['n_components']!=1:
        raise ValueError('Spherical triangulation lost opening topology')
    return directions,f,boundaries


def reconstruct_organoid(villus, crypts, *, n_points=4096, n_rings=32, n_sectors=128, collar_fraction=.20, match_tangents=True):
    """Decode physical components, fresh host mesh and a host-owned shared rim.

    Only representations and numerical sampling settings are used. Existing
    source meshes, source boundary samples and source triangulations are absent.
    """
    if not 0<collar_fraction<.5:raise ValueError('Collar fraction must be between 0 and .5')
    phi=np.arange(n_sectors)*2*np.pi/n_sectors
    raw=[reconstruct_radial(c,n_rings=n_rings,n_sectors=n_sectors) for c in crypts]
    rims=[reconstruct_radial(c,np.column_stack([np.full(n_sectors,np.pi/2),phi])) for c in crypts]
    loops=[x-villus.origin for x in rims]
    directions,faces,boundaries=sphere_with_openings(loops,n_points=n_points)
    body=reconstruct_villus(villus,directions)
    vertices=[body];all_faces=[faces];components=[np.zeros(len(faces),int)];diagnostics=[];count=len(body)
    for i,(c,(v,f),rim,boundary) in enumerate(zip(crypts,raw,rims,boundaries)):
        q,_=c.basis.reference_mesh(n_rings,n_sectors)
        target=body[boundary];delta=target-rim
        t=np.clip((q[:,0]/(np.pi/2)-(1-collar_fraction))/collar_fraction,0,1)
        weight=t*t*(3-2*t)
        sector=np.mod(np.rint(q[:,1]*n_sectors/(2*np.pi)).astype(int),n_sectors)
        adjusted=v+weight[:,None]*delta[sector]
        if match_tangents:
            # Cubic Hermite correction: zero displacement/derivative at the
            # inner collar, shared position and host tangent plane at the rim.
            step=1e-5
            inner=reconstruct_radial(c,np.column_stack([np.full(n_sectors,np.pi/2-step),phi]))
            inner2=reconstruct_radial(c,np.column_stack([np.full(n_sectors,np.pi/2-2*step),phi]))
            tangent=(3*rim-4*inner+inner2)/(2*step)
            normal=surface_normals(villus,target-villus.origin)
            # Use an analytic-parameter finite difference for the rim tangent,
            # rather than chords of the displayed boundary polygon.
            plus=reconstruct_radial(c,np.column_stack([np.full(n_sectors,np.pi/2),phi+step]))
            minus=reconstruct_radial(c,np.column_stack([np.full(n_sectors,np.pi/2),phi-step]))
            along=reconstruct_villus(villus,plus-villus.origin)-reconstruct_villus(villus,minus-villus.origin)
            along/=np.linalg.norm(along,axis=1)[:,None]
            parallel=np.sum(tangent*along,axis=1)
            transverse=np.sqrt(np.maximum(np.sum(tangent*tangent,axis=1)-parallel**2,0))
            desired=parallel[:,None]*along+transverse[:,None]*np.cross(along,normal)
            derivative=desired-tangent
            adjusted+=((t**3-t**2)*collar_fraction*np.pi/2)[:,None]*derivative[sector]
        rim_ids=np.flatnonzero(np.isclose(q[:,0],np.pi/2))
        if len(rim_ids)!=n_sectors:raise ValueError('Unexpected cap sampling topology')
        interior=np.flatnonzero(~np.isclose(q[:,0],np.pi/2))
        mapping=np.empty(len(v),int);mapping[interior]=count+np.arange(len(interior));mapping[rim_ids]=boundary[sector[rim_ids]]
        vertices.append(adjusted[interior]);count+=len(interior)
        all_faces.append(mapping[f]);components.append(np.full(len(f),i+1,int))
        displacement=np.linalg.norm(delta,axis=1)/c.frame.scale
        diagnostics.append(dict(crypt=i,collar_fraction=collar_fraction,match_tangents=match_tangents,
            collar_movement_max_relative=float(np.linalg.norm(adjusted-v,axis=1).max()/c.frame.scale),rim_adjustment_rms_relative=float(np.sqrt(np.mean(displacement**2))),
            rim_adjustment_max_relative=float(displacement.max())))
    v=np.concatenate(vertices);f=np.concatenate(all_faces);component=np.concatenate(components)
    audit=topology(v,f);audit.pop('loops')
    if audit['boundary_edges'] or audit['nonmanifold_edges'] or audit['inconsistent_edges'] or audit['euler']!=2:
        raise ValueError('Decoded components did not weld consistently: '+str(audit))
    return dict(vertices=v,faces=f,component=component,body_directions=directions,body_vertices=body,
                body_faces=faces,attachments=diagnostics,topology=audit)


def save_organoid(path, villus, crypts, *, metadata=None):
    """Compact coefficient/pose archive; no source meshes or sampled rim curves."""
    data=dict(villus_coefficients=villus.coefficients,villus_degree=villus.degree,
              villus_origin=villus.origin,villus_log_scale=villus.log_scale)
    for i,c in enumerate(crypts):
        for name,value in dict(coefficients=c.coefficients,opening=c.opening_coefficients,degree=c.degree,
                               origin=c.frame.origin,axes=c.frame.axes,scale=c.frame.scale).items():data[f'crypt_{i}_{name}']=value
    data['metadata_json']=json.dumps(dict(schema='joint_radial_organoid_v1',n_crypts=len(crypts),
        villus_diagnostics=villus.diagnostics,source=metadata or {},assembly='host_owned_rim_with_tangent_matched_Hermite_collar'))
    np.savez_compressed(path,**data)


def load_organoid_representation(path):
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z['metadata_json'].item()))
        if meta['schema']!='joint_radial_organoid_v1':raise ValueError('Unknown joint representation')
        v=VillusRepresentation(z['villus_coefficients'].copy(),int(z['villus_degree']),z['villus_origin'].copy(),float(z['villus_log_scale']),meta['villus_diagnostics'])
        crypts=[]
        for i in range(meta['n_crypts']):
            p=f'crypt_{i}_';frame=RadialFrame(z[p+'origin'].copy(),z[p+'axes'].copy(),float(z[p+'scale']))
            crypts.append(RadialRepresentation(z[p+'coefficients'].copy(),z[p+'opening'].copy(),int(z[p+'degree']),frame))
    return v,crypts,meta
