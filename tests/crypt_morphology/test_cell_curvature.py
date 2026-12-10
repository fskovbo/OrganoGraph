import numpy as np
import pytest
from organograph.crypt_morphology.basis import CapBasis
from organograph.crypt_morphology.radial_representation import RadialFrame, RadialRepresentation
from organograph.crypt_morphology.cell_curvature import sample_cell_curvature


def sphere(scale):
    return RadialRepresentation(np.zeros(CapBasis.build(4).n_modes), np.zeros(5), 4,
        RadialFrame(np.zeros(3), np.eye(3), scale))


def test_cell_curvature_sphere_scale_and_explicit_pole_rim_exclusions():
    q=np.array([[0.,0.],[.2,.3],[.2,.3],[.8,2.],[np.pi/2,0.],[1.8,.2],[np.nan,0.]])
    a=sample_cell_curvature(sphere(3),q);b=sample_cell_curvature(sphere(9),q)
    np.testing.assert_array_equal(a['valid_curvature'],[False,True,True,True,False,False,False])
    good=a['valid_curvature']
    np.testing.assert_allclose(a['H'][good],1/3,rtol=1e-12)
    np.testing.assert_allclose(a['K'][good],1/9,rtol=1e-12)
    np.testing.assert_allclose(a['H_R'][good],b['H_R'][good],rtol=1e-12)
    np.testing.assert_allclose(a['K_R2'][good],b['K_R2'][good],rtol=1e-12)
    assert np.isnan(a['H'][~good]).all()
    assert a['curvature_status'][-1]=='nonfinite_coordinates'


def test_angular_mask_is_independent_of_cell_identity_and_depth_membership():
    a=sample_cell_curvature(sphere(2),np.array([[.1,0.],[.2,0.]]),angular_margin_degrees=10)
    np.testing.assert_array_equal(a['valid_curvature'],[False,True])
    with pytest.raises(ValueError):sample_cell_curvature(sphere(2),np.array([[.1,0.]]),angular_margin_degrees=0)
