"""Synthetic calibration, topology and projection checks for Bcat notebook 21."""
import numpy as np
import pytest

from organograph.mesh.apical import apical_mesh
from organograph.projection.apical import project_nuclei, sample_apical
from organograph.projection.volume import project_volume_to_surface
from test_volume_projection import box


def test_cavity_in_anisotropic_stack_excludes_exterior_and_satellite():
    spacing = np.array([.8, .4, .3])
    origin = np.array([11., -7., 4.])
    center = np.array([14, 33, 39])
    ijk = np.indices((35, 68, 84)).transpose(1, 2, 3, 0)
    radius = np.linalg.norm((ijk-center)*spacing, axis=-1)
    labels = ((radius >= 6.) & (radius < 10.)).astype(np.uint8)*22
    labels[14, 33, 65] = 0  # second enclosed component
    labels[14, 33, 58:63] = 0  # spur
    mesh, qc = apical_mesh(labels, 22, origin_xyz=origin, spacing_zyx=spacing,
                            target_vertices=500, grid_um=.35, opening_um=.8, sigma_um=.5)
    assert qc['cavities'] == 2 and qc['euler'] == 2
    assert len(mesh.v) == 500 and len(mesh.f) == 996
    assert .90 < qc['volume_fraction'] < 1.05
    radii = np.linalg.norm(mesh.v - (origin + (center*spacing)[::-1]), axis=1)
    np.testing.assert_allclose(radii, 6., atol=.55)
    labels[14, 33, 39:] = 0  # opening to exterior
    with pytest.raises(ValueError, match='No enclosed lumen'):
        apical_mesh(labels, 22, spacing_zyx=spacing)


def test_lumen_normal_samples_tissue_and_stops_at_first_exit():
    mesh = box([2., 2., 2.], [6., 6., 6.], top_center=True)
    image = np.indices((14, 12, 12))[0].astype(np.uint16)*10
    labels = np.zeros_like(image)
    labels[7:10] = 8
    labels[11:] = 8
    data = sample_apical(mesh, image, labels, 8, origin_xyz=(0., 0., 0.),
                          spacing_zyx=(1., 1., 1.), step_um=1., max_depth_um=6.)
    np.testing.assert_allclose(data['sample_xyz'][:len(mesh.v)], mesh.v)
    np.testing.assert_allclose(data['profiles'][8], [np.nan, 70., 80., 90., np.nan, np.nan, np.nan])
    np.testing.assert_allclose(data['normals_xyz'][8], [0., 0., 1.])
    with pytest.raises(ValueError, match='direction'):
        project_volume_to_surface(mesh, image, direction='invalid', spacing_zyx=(1., 1., 1.))


def test_closest_triangle_preserves_coincident_projections_and_lumen_flag():
    mesh = box([1., 1., 1.], [7., 7., 7.])
    nuclei = np.array([[3., 4., 10.], [3., 4., 50.], [3., 4., 6.]])
    projected = project_nuclei(mesh, nuclei)
    np.testing.assert_allclose(projected['projected_xyz'], np.tile([3., 4., 7.], (3, 1)))
    np.testing.assert_allclose(projected['distance_um'], [3., 43., 1.])
    np.testing.assert_array_equal(projected['inside_lumen'], [False, False, True])
