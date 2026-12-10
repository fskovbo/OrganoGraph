import numpy as np
from scipy.spatial.transform import Rotation
from organograph.organoid_morphology.villus import VillusRepresentation,reconstruct_villus,fibonacci_sphere
from organograph.organoid_morphology.transforms import sphere_quadrature,transform_organoid,pack_attachment,unpack_attachment,principal_frame
from organograph.crypt_morphology.radial_representation import RadialRepresentation,RadialFrame,reconstruct_radial
from organograph.crypt_morphology.basis import CapBasis


def test_harmonic_rotation_and_attachment_recovery_preserve_geometry():
    rng=np.random.default_rng(8);degree=6
    v=VillusRepresentation(rng.normal(0,.03,(degree+1)**2-1),degree,np.array([4.,-3.,2.]),np.log(20))
    b=CapBasis.build(6)
    c=RadialRepresentation(rng.normal(0,.02,b.n_modes),np.r_[0.,np.zeros(8)],6,
        RadialFrame(v.origin+[18.,7.,5.],Rotation.from_rotvec([.2,.4,.7]).as_matrix(),8.))
    d=fibonacci_sphere(300);axes=Rotation.from_rotvec([.3,-.5,.8]).as_matrix()
    vr,cs=transform_organoid(v,[c],axes)
    np.testing.assert_allclose(reconstruct_villus(vr,d),(reconstruct_villus(v,d@axes.T)-v.origin)@axes,atol=1e-10)
    q=np.array([[.4,.2],[1.,2.],[np.pi/2,3.]])
    np.testing.assert_allclose(reconstruct_radial(cs[0],q),(reconstruct_radial(c,q)-v.origin)@axes,atol=1e-10)
    recovered=unpack_attachment(v,c,pack_attachment(v,c))
    np.testing.assert_allclose(reconstruct_radial(recovered,q),reconstruct_radial(c,q),atol=1e-10)
    dirs,w,m=sphere_quadrature(degree)
    np.testing.assert_allclose(4*np.pi*m.T@(w[:,None]*m),np.eye(m.shape[1]),atol=1e-12)


def test_principal_frame_equivariance_and_no_reflection():
    rng=np.random.default_rng(9);p=rng.normal(size=(500,3))*[4,2,1];p[:,0]+=np.exp(p[:,2])
    w=np.ones(len(p))/len(p);x=p-w@p;cov=x.T@(w[:,None]*x)
    frame,info=principal_frame(cov,p,w)
    r=Rotation.from_rotvec([.4,.2,-.7]).as_matrix();new,_=principal_frame(r@cov@r.T,p@r.T+[10,20,30],w)
    np.testing.assert_allclose(new,r@frame,atol=1e-10)
    assert np.linalg.det(frame)>.999999


def test_villus_descriptors_sphere_and_physical_scaling():
    from organograph.organoid_morphology.measurements import villus_morphometrics
    base=VillusRepresentation(np.zeros(24),4,np.zeros(3),np.log(10.))
    larger=VillusRepresentation(np.zeros(24),4,np.array([3.,4.,5.]),np.log(20.))
    a,_,_=villus_morphometrics(base,n_points=2048)
    b,_,_=villus_morphometrics(larger,n_points=2048)
    assert abs(a['villus_volume']/(4*np.pi*10**3/3)-1)<.01
    assert abs(a['villus_area']/(4*np.pi*10**2)-1)<.01
    assert abs(a['villus_sphericity']-1)<.01
    for name,factor in [('villus_rms',2),('villus_area',4),('villus_volume',8),('villus_elongation',1),('villus_flatness',1),('villus_sphericity',1)]:
        np.testing.assert_allclose(b[name],factor*a[name],rtol=1e-12)


def test_opening_perturbation_adds_slopes_without_losing_original_cut():
    from organograph.organoid_morphology.variants import perturb_cut
    base={'offset_fraction':.2,'angle_degrees':5.,'direction_degrees':90.}
    same=perturb_cut(base)
    for key in base:np.testing.assert_allclose(same[key],base[key],atol=1e-14)
    changed=perturb_cut(base,offset=.05,tilt=-5,direction=90)
    np.testing.assert_allclose(changed['angle_degrees'],0,atol=1e-14)
    assert changed['offset_fraction']==.25
