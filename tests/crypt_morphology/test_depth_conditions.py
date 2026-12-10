import numpy as np
import pytest
from organograph.crypt_morphology.depth_conditions import projected_depth_coordinate, cropped_composition
from organograph.crypt_morphology.unevenness_study import synthetic_mesh
from organograph.crypt_morphology.selected_morphometrics import FEATURES, mesh_morphometrics, transform_features


def test_depth_coordinate_uses_physical_plane_not_cap_angle():
    v, f, b = synthetic_mesh('hemisphere')
    points = np.array([[0., 0., 1.], [0., 0., .25], [0., 0., 0.], [0., 0., 1.02]])
    s, _ = projected_depth_coordinate(points, v, f, b)
    np.testing.assert_allclose(s, [0., .75, 1., -.02], atol=1e-10)
    q = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]
    other, _ = projected_depth_coordinate(5*points@q+3, 5*v@q+3, f[:, ::-1], b[::-1])
    np.testing.assert_allclose(other, s, atol=1e-10)


def test_count_and_composition_denominators_are_different():
    labels = np.array([0]*4+[1]*6)
    s = np.array([.1]*4+[.8]*6)
    values, keep = cropped_composition(labels, s)
    assert values['n_cells'] == 10 and values['composition_n_cells'] == 4
    assert values['condition_valid'] and keep.sum() == 4
    assert values['fraction_LGR5'] == 1 and values['full_fraction_LGR5'] == .4
    assert values['fraction_Chroma'] == 0
    assert not cropped_composition(labels[:9], s[:9])[0]['condition_valid']
    empty, _ = cropped_composition(labels, np.ones(10))
    assert not empty['condition_valid'] and empty['condition_exclusion'] == 'empty_bottom75'
    assert np.isnan(empty['fraction_LGR5'])


def test_threshold_includes_boundary_and_counts_duplicate_projections_as_cells():
    labels = np.zeros(10, int)
    values, keep = cropped_composition(labels, np.array([.75]*5+[.750001]*5))
    assert values['composition_n_cells'] == 5 and keep.sum() == 5
    with pytest.raises(ValueError): cropped_composition(labels, np.full(10, np.nan))


def test_selected_morphology_contract_and_zero_transforms():
    v, f, b = synthetic_mesh('hemisphere')
    values, audit = mesh_morphometrics(v, f, b)
    assert len(FEATURES) == 10 and list(values) == list(FEATURES)
    assert np.isfinite(list(values.values())).all()
    assert 'relative_opening_size' not in values
    result = transform_features([[0., 0., 0., 1.]],
        ['lateral_offset_relative', 'centroid_bending_relative', 'elliptical_unevenness', 'widest_position_s'])
    np.testing.assert_allclose(result, [[0., 0., 0., 1.]])
