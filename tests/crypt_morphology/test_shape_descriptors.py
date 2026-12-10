import numpy as np
import pytest
from organograph.crypt_morphology.basis import CapBasis
from organograph.crypt_morphology.shape_descriptors import (
    DESCRIPTORS,DescriptorConfig,SectionTopology,polygon_moments,mesh_shape_descriptors,RadialShapeMeasurements)
from organograph.crypt_morphology.radial_representation import RadialRepresentation,RadialFrame


def cap(angle=np.pi/2,rings=32,sectors=128):
    q,f=CapBasis.build(4).reference_mesh(rings,sectors);theta=q[:,0]*angle/(np.pi/2);phi=q[:,1]
    v=np.column_stack([np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)])
    return v,f,np.arange(len(v)-sectors,len(v))


def test_opening_polygon_moments_ellipse_and_subdivision():
    t=np.arange(512)*2*np.pi/512;p=np.column_stack([2*np.cos(t),np.sin(t)])
    a=polygon_moments(p);b=polygon_moments(np.stack([p,(p+np.roll(p,-1,axis=0))/2],axis=1).reshape(-1,2)[::-1])
    assert a['aspect_ratio']==pytest.approx(.5,abs=1e-10)
    assert a['area']==pytest.approx(2*np.pi,rel=1e-4)
    np.testing.assert_allclose(a['covariance'],b['covariance'],atol=1e-12)


def test_s_convention_and_budded_versus_bulged():
    results=[]
    for angle in [np.pi/3,np.pi/2,2*np.pi/3]:
        v,f,b=cap(angle);m,a,p=mesh_shape_descriptors(v,f,b,roughness=False)
        assert a['profile_success_fraction']==1
        assert set(m)==set(DESCRIPTORS)
        results.append(m)
    shallow,hemi,bud=results
    assert shallow['widest_position_s']==hemi['widest_position_s']==1
    assert shallow['body_to_opening_radius']<1 and hemi['body_to_opening_radius']<1
    assert bud['body_to_opening_radius']>1.13
    assert bud['widest_position_s']==pytest.approx(2/3,abs=.04)
    assert hemi['radius_one_third_to_opening']==pytest.approx(np.sqrt(5/9),abs=.002)
    assert hemi['radius_one_third_to_two_thirds']==pytest.approx(np.sqrt(5/8),abs=.002)


def test_pose_scale_winding_and_section_ellipticity():
    v,f,b=cap();v*=np.array([1.,.6,1.2])
    a,info,_=mesh_shape_descriptors(v,f,b,roughness=False)
    assert a['opening_aspect_ratio']==pytest.approx(.6,abs=.002)
    assert a['section_aspect_ratio_median']==pytest.approx(.6,abs=.003)
    q=np.linalg.qr(np.random.default_rng(11).normal(size=(3,3)))[0]
    other,_,_=mesh_shape_descriptors(7*v@q+[2,3,5],f[:,::-1],np.roll(b[::-1],11),roughness=False)
    for key in DESCRIPTORS:
        if np.isfinite(a[key]):assert other[key]==pytest.approx(a[key]*(7 if key=='transverse_rms_size' else 1),abs=1e-7)


def test_lean_is_not_called_bending():
    v,f,b=cap();lean=v.copy();lean[:,0]+=.4*lean[:,2]
    bend=v.copy();bend[:,0]+=.5*bend[:,2]**2
    a,_,_=mesh_shape_descriptors(lean,f,b,roughness=False);c,_,_=mesh_shape_descriptors(bend,f,b,roughness=False)
    assert a['lateral_offset_relative']>.1
    assert a['centroid_bending_relative']<.002
    assert c['centroid_bending_relative']>a['centroid_bending_relative']*3
    assert c['centroid_tortuosity_excess']>a['centroid_tortuosity_excess']


def test_open_or_multiple_section_loops_are_not_silently_selected():
    v,f,b=cap();top=SectionTopology(f)
    with pytest.raises(ValueError,match='open boundary'):top.section(v,np.zeros(3),np.array([1.,0,0]),1.)
    vv=np.vstack([v,v+[3,0,0]]);ff=np.vstack([f,f+len(v)])
    with pytest.raises(ValueError,match='Multiple'):SectionTopology(ff).section(vv,np.array([0,0,.5]),np.array([0,0,1.]),1.)


def test_intrinsic_roughness_constant_curvature_scale_and_corrugation():
    from organograph.crypt_morphology.shape_descriptors import intrinsic_roughness
    from organograph.crypt_morphology.patches import surface_moments
    v,f,b=cap();rms=surface_moments(v,f)[2];cfg=DescriptorConfig()
    a,_=intrinsic_roughness(v,f,b,rms,cfg,np.ones(len(v)))
    scaled,_=intrinsic_roughness(4*v+10,f,b,4*rms,cfg,np.ones(len(v))/4)
    assert a['curvature_roughness_relative']<1e-10
    np.testing.assert_allclose(list(a.values()),list(scaled.values()),atol=1e-10)
    theta=np.arccos(v[:,2]);phi=np.arctan2(v[:,1],v[:,0])
    bump=v*(1+.08*np.sin(theta)**4*np.sin(2*theta)**2*np.cos(8*phi))[:,None]
    c,_=intrinsic_roughness(bump,f,b,surface_moments(bump,f)[2],cfg)
    small=v*(1+.04*np.sin(theta)**4*np.sin(2*theta)**2*np.cos(8*phi))[:,None]
    middle,_=intrinsic_roughness(small,f,b,surface_moments(small,f)[2],cfg)
    assert c['surface_roughness_relative']>middle['surface_roughness_relative']>a['surface_roughness_relative']


def test_radial_operator_sphere_and_physical_scale():
    import torch
    torch.set_num_threads(1)
    basis=CapBasis.build(4);rep=RadialRepresentation(np.zeros(basis.n_modes),np.zeros(3),4,RadialFrame(np.zeros(3),np.eye(3),3.))
    op=RadialShapeMeasurements(4,1,DescriptorConfig(rings=16,sectors=64))
    m,a,p=op.measure(rep)
    assert m['curvature_roughness_relative']<1e-10
    assert m['widest_position_s']==1 and a['profile_success_fraction']==1
    assert all(np.isfinite(v) for v in m.values())
    assert a['timing_ms']['total_compute_ms']>0


def test_nonplanar_opening_uses_explicit_virtual_closure():
    v,f,b=cap();theta=np.arccos(v[:,2]);phi=np.arctan2(v[:,1],v[:,0])
    # Deform the surface smoothly. Moving only rim vertices produces extra
    # loops in the last ring, which the separate contour test rightly rejects.
    v[:,2]+=.15*np.sin(theta)**6*np.cos(2*phi)
    m,a,p=mesh_shape_descriptors(v,f,b,roughness=False)
    assert a['profile_success_fraction']==1
    assert a['profile_closure_method']=='arclength_centroid_fan'
    assert max(row['closure_fraction'] for row in p)>0
    assert m['opening_nonplanarity']>0
    assert all(0<=row['closure_fraction']<=1 for row in p)


def test_covariance_uses_common_complete_baselines_and_records_pair_counts(tmp_path):
    import pandas as pd
    from organograph.crypt_morphology.shape_descriptor_study import covariance_tables
    keys=list(DESCRIPTORS);rng=np.random.default_rng(4)
    d=pd.DataFrame(rng.normal(size=(8,len(keys))),columns=keys)
    d['sample_id']=[str(i) for i in range(len(d))];d['organoid_id']=d.sample_id;d['dataset']='example';d['day']=4.
    d.loc[0,keys[0]]=np.nan
    complete=covariance_tables(d,tmp_path)
    assert complete.sum()==7
    actual=pd.read_csv(tmp_path/'covariance.csv',index_col=0).to_numpy()
    np.testing.assert_allclose(actual,np.cov(d.loc[complete,keys].to_numpy(),rowvar=False),atol=1e-12)
    assert np.linalg.eigvalsh(actual).min()>-1e-12
    n=pd.read_csv(tmp_path/'pairwise_counts.csv',index_col=0)
    assert n.iloc[0,0]==7 and n.iloc[1,1]==8
