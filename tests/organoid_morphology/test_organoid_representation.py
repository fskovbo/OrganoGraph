import numpy as np
import pytest
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from organograph.organoid_morphology.villus import (sphere_basis, fibonacci_sphere, fit_villus,
    choose_origin, reconstruct_villus, surface_normals, VillusRepresentation, save_villus, load_villus)
from organograph.organoid_morphology.partition import partition_membrane, topology
from organograph.organoid_morphology.assembly import (sphere_with_openings, reconstruct_organoid,
    save_organoid, load_organoid_representation)
from organograph.crypt_morphology.radial_representation import fit_radial_representation
from organograph.crypt_morphology.patches import extract_patch
from organograph.crypt_morphology.mesh_quality import mesh_quality_metrics


def sphere(n=1200, axes=(1,1,1)):
    d=fibonacci_sphere(n);f=ConvexHull(d).simplices.copy()
    flip=np.einsum('ij,ij->i',np.cross(d[f[:,1]]-d[f[:,0]],d[f[:,2]]-d[f[:,0]]),d[f].mean(1))<0
    f[flip]=f[flip][:,[0,2,1]]
    return d*np.asarray(axes),f


CONFIG=dict(max_displacement_fraction=.25,collar_fraction=.45,boundary_smoothing_fraction=.1,smoothing_max_movement_fraction=.1)


def test_real_harmonics_common_order_orthogonality_and_constant_scale():
    d=fibonacci_sphere(12000);b=sphere_basis(d,5,constant=True)
    np.testing.assert_allclose(4*np.pi*b.T@b/len(d),np.eye(36),atol=2e-4)
    assert sphere_basis(d,5).shape==(12000,35)
    r=VillusRepresentation(np.zeros(35),5,np.array([1.,2.,3.]),np.log(7.))
    np.testing.assert_allclose(np.linalg.norm(reconstruct_villus(r,d)-r.origin,axis=1),7.)
    np.testing.assert_allclose(surface_normals(r,d[:200]),d[:200],atol=1e-9)
    with pytest.raises(ValueError,match='regular radial origin'):
        v,f=sphere(300)
        fit_villus(v,f,degree=4,origin=np.array([2.,0.,0.]))


def test_sphere_and_ellipsoid_fit_scale_rotation_and_serialization(tmp_path):
    v,f=sphere(1800,(2,1.5,1));o,info=choose_origin(v,f)
    r=fit_villus(v,f,degree=12,origin=o)
    test=fibonacci_sphere(900)
    target=1/np.sqrt(np.sum((test/np.array([2,1.5,1]))**2,axis=1))
    pred=np.linalg.norm(reconstruct_villus(r,test)-o,axis=1)
    assert np.sqrt(np.mean((pred-target)**2))<.01
    rot=Rotation.from_rotvec([.4,-.3,.7]).as_matrix();shift=np.array([20.,-3.,8.])
    vr=3*v@rot.T+shift;orr,_=choose_origin(vr,f)
    np.testing.assert_allclose(orr,3*o@rot.T+shift,atol=1e-8)
    rr=fit_villus(vr,f,degree=12,origin=orr)
    np.testing.assert_allclose(reconstruct_villus(rr,test@rot.T),3*reconstruct_villus(r,test)@rot.T+shift,atol=1e-8)
    save_villus(tmp_path/'v.npz',r);loaded=load_villus(tmp_path/'v.npz')
    np.testing.assert_array_equal(reconstruct_villus(loaded,test),reconstruct_villus(r,test))


def test_exact_partition_preserves_parent_and_replays_shared_rims():
    v,f=sphere(900);ids=[np.flatnonzero(v[:,2]>.65),np.flatnonzero(v[:,2]<-.65)]
    parts,whole=partition_membrane(v,f,ids,CONFIG)
    assert whole['area_relative_error']<1e-12
    assert whole['topology']['boundary_edges']==0 and whole['topology']['euler']==2
    assert parts[0]['topology']['euler']==0 and len(parts[0]['boundaries'])==2
    for p in parts:np.testing.assert_allclose(p['interpolation']@v,p['vertices'],atol=1e-12)
    _,reverse=partition_membrane(v,f,ids[::-1],CONFIG)
    assert reverse['area_relative_error']<1e-12


def test_coefficient_only_assembly_permutation_and_archive(tmp_path):
    v,f=sphere(1600);ids=[np.flatnonzero(v[:,2]>.65),np.flatnonzero(v[:,2]<-.65)]
    parts,_=partition_membrane(v,f,ids,CONFIG);body=parts[0]
    origin,_=choose_origin(body['vertices'],body['faces']);rep=fit_villus(body['vertices'],body['faces'],degree=8,origin=origin)
    crypts=[fit_radial_representation(extract_patch(p['vertices'],p['faces']),degree=8,opening_order=4) for p in parts[1:]]
    a=reconstruct_organoid(rep,crypts,n_points=800,n_rings=16,n_sectors=64)
    assert a['topology']['euler']==2 and a['topology']['boundary_edges']==0
    assert not mesh_quality_metrics(a['vertices'],a['faces'])['geometry_warning']
    b=reconstruct_organoid(rep,crypts[::-1],n_points=800,n_rings=16,n_sectors=64)
    # Same continuous geometry and spherical sampling; vertex records may reorder.
    from scipy.spatial import cKDTree
    assert cKDTree(a['vertices']).query(b['vertices'])[0].max()<1e-10
    save_organoid(tmp_path/'joint.npz',rep,crypts)
    loaded,cs,_=load_organoid_representation(tmp_path/'joint.npz')
    c=reconstruct_organoid(loaded,cs,n_points=800,n_rings=16,n_sectors=64)
    np.testing.assert_array_equal(c['faces'],a['faces']);np.testing.assert_array_equal(c['vertices'],a['vertices'])
    with np.load(tmp_path/'joint.npz') as z:
        assert not any('vertices' in n or 'faces' in n or 'boundary' in n for n in z.files)


def test_overlapping_openings_are_rejected():
    phi=np.arange(64)*2*np.pi/64
    loop=np.column_stack([.4*np.cos(phi),.4*np.sin(phi),np.full(64,np.sqrt(1-.4**2))])
    other=loop@Rotation.from_rotvec([0,.2,0]).as_matrix().T
    with pytest.raises(ValueError,match='cross|Overlapping|outside'):
        sphere_with_openings([loop,other],n_points=300)


def test_boundary_refinement_keeps_valid_baseline_and_physical_candidate_costs():
    from organograph.organoid_morphology.refinement import opening_candidates, iter_boundary_refinements
    v,f=sphere(800);ids=[np.flatnonzero(v[:,2]>.65)]
    trials=[]
    candidate=next(iter_boundary_refinements(v,f,ids,CONFIG,trials=trials,max_trials=1))
    assert candidate['variants']==[{}] and len(trials)==1
    patch=extract_patch(v,f,ids[0])
    a={str(variant):cost for cost,variant in opening_candidates(patch)}
    rotation=Rotation.from_rotvec([.3,-.2,.4]).as_matrix()
    transformed=extract_patch(3*v@rotation.T+[30.,-8.,4.],f,ids[0])
    b={str(variant):cost for cost,variant in opening_candidates(transformed)}
    assert a.keys()==b.keys()
    np.testing.assert_allclose(list(a.values()),[b[k] for k in a],atol=1e-12)


def test_outward_refinement_recovers_synthetic_retained_necks():
    from scipy.interpolate import PchipInterpolator
    from organograph.organoid_morphology.refinement import iter_boundary_refinements
    # Two opposite buds: retaining the widening necks demands incompatible
    # radial origins on opposite sides of the central body.
    z=np.linspace(-2.09,2.09,100);sectors=48;phi=np.arange(sectors)*2*np.pi/sectors
    radius=PchipInterpolator([0,.65,.9,1.,1.15,1.45,1.85,2.1],[1,.76,.4,.35,.47,.62,.4,0])(abs(z))
    rings=np.stack([radius[:,None]*np.cos(phi),radius[:,None]*np.sin(phi),
                    np.broadcast_to(z[:,None],(len(z),sectors))],axis=-1).reshape(-1,3)
    v=np.vstack([[0,0,-2.1],rings,[0,0,2.1]])
    f=[[0,1+(j+1)%sectors,1+j] for j in range(sectors)]
    for i in range(len(z)-1):
        for j in range(sectors):
            a=1+i*sectors+j;b=1+i*sectors+(j+1)%sectors
            f.extend([[a,b,a+sectors],[b,b+sectors,a+sectors]])
    f.extend([[len(v)-1,1+(len(z)-1)*sectors+j,1+(len(z)-1)*sectors+(j+1)%sectors] for j in range(sectors)])
    f=np.asarray(f);ids=[np.flatnonzero(v[:,2]>1.04),np.flatnonzero(v[:,2]<-1.04)]
    original=v.copy();parts,_=partition_membrane(v,f,ids,CONFIG)
    with pytest.raises(ValueError,match='No regular radial origin'):
        choose_origin(parts[0]['vertices'],parts[0]['faces'])
    trials=[]
    result=next(iter_boundary_refinements(v,f,ids,CONFIG,trials=trials,angles=(),max_trials=30))
    assert all(0 < variant['offset_fraction'] <= .25 for variant in result['variants'])
    assert result['partition']['area_relative_error']<1e-10
    assert result['partition']['topology']['boundary_edges']==0
    assert result['origin_info']['checked_overlaps']
    np.testing.assert_array_equal(v,original)
    for part in result['parts']:
        np.testing.assert_allclose(part['interpolation']@v,part['vertices'],atol=1e-12)
    # The depth-bounded search must also recover this known neck failure,
    # with measured growth checked against the original smoothed cuts.
    from organograph.organoid_morphology.length_refinement import iter_length_refinements
    limited=next(iter_length_refinements(v,f,ids,CONFIG,max_trials=30,max_length_increase=.20))
    assert all(x['guarded_length_increase'] <= .20+1e-9 for x in limited['lengths'])
    assert all(variant.get('offset_fraction',0) > 0 for variant in limited['variants'])
    assert limited['partition']['area_relative_error'] < 1e-10
    assert limited['origin_info']['checked_overlaps']


def test_length_guard_uses_original_axis_and_is_rigid_scale_equivariant():
    from organograph.organoid_morphology.length_refinement import crypt_length_change
    from dataclasses import replace
    # A spherical cap: tilting the rim normal can make the apparent depth
    # smaller, but it cannot hide an extension along the original opening axis.
    v,f=sphere(1500);ids=np.flatnonzero(v[:,2]>.4)
    old=extract_patch(v,f,ids)
    new=extract_patch(v,f,np.flatnonzero(v[:,2]>.2))
    m=crypt_length_change(old,new)
    assert m['guarded_length_increase']>.2
    rot=Rotation.from_rotvec([.3,-.8,.4]).as_matrix()
    def moved(p):
        return replace(p,vertices=7*p.vertices@rot.T+[12.,-23.,9.])
    transformed=crypt_length_change(moved(old),moved(new))
    for key in ['length_relative_change','original_axis_length_relative_change','guarded_length_increase']:
        assert transformed[key]==pytest.approx(m[key],abs=1e-12)
    assert transformed['baseline_length']==pytest.approx(7*m['baseline_length'])
    # Keep the new rim centroid but turn its fitted plane. The original-axis
    # depth remains visible even when the current-normal depth is smaller.
    tilted=new.vertices.copy();rim=tilted[new.boundary];center=rim.mean(0)
    tilted[new.boundary]=(rim-center)@Rotation.from_rotvec([0,.45,0]).as_matrix().T+center
    tilted=replace(new,vertices=tilted)
    t=crypt_length_change(old,tilted)
    assert t['original_axis_length_relative_change']>.2
    assert t['guarded_length_increase']>=t['original_axis_length_relative_change']


def test_cached_partition_combined_shift_and_unchanged_other_crypt():
    from organograph.organoid_morphology.partition import prepare_crypt_cut, cut_prepared_crypt, partition_from_cuts
    v,f=sphere(1200);ids=[np.flatnonzero(v[:,2]>.6),np.flatnonzero(v[:,2]<-.6)]
    original,_=partition_membrane(v,f,ids,CONFIG)
    prepared=[prepare_crypt_cut(v,f,ids,i,CONFIG) for i in range(2)]
    baseline=[cut_prepared_crypt(p,{}) for p in prepared]
    replay,_=partition_from_cuts(v,f,baseline)
    for a,b in zip(original,replay):
        np.testing.assert_array_equal(a['vertices'],b['vertices'])
        np.testing.assert_array_equal(a['faces'],b['faces'])
    expanded=dict(CONFIG,max_displacement_fraction=.6,collar_fraction=.8)
    p=prepare_crypt_cut(v,f,ids,0,expanded)
    shifted=cut_prepared_crypt(p,dict(offset_fraction=.15,angle_degrees=5.,direction_degrees=45.))
    parts,whole=partition_from_cuts(v,f,[shifted,baseline[1]])
    assert whole['area_relative_error']<1e-12
    np.testing.assert_array_equal(parts[2]['vertices'],original[2]['vertices'])
    for part in parts:
        np.testing.assert_allclose(part['interpolation']@v,part['vertices'],atol=1e-12)
