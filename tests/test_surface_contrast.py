import numpy as np
import pytest

from organograph.projection.contrast import equalize_surface_contrast, surface_contrast_reference


def test_background_and_sub_background_measurements_unchanged_continuous_signal_retained():
    values = np.array([4., 10., 10.1, 15., 30., 50.])
    stats = dict(local_low=np.full(6, 10.), local_high=np.full(6, 30.))
    before = values.copy()
    result = equalize_surface_contrast(values, stats, target_contrast=40.)
    np.testing.assert_allclose(result['equalized'], [4., 10., 10.2, 20., 50., 90.])
    np.testing.assert_array_equal(result['background'], 10.)
    np.testing.assert_array_equal(values, before)
    assert result['equalized'].max() > stats['local_high'].max()  # No clipping of intensity.


def test_different_backgrounds_and_contrasts_share_target_excess_without_flattening_background():
    background = np.array([10., 100., 1000.])
    span = np.array([10., 20., 40.])
    stats = dict(local_low=background, local_high=background + span)
    result = equalize_surface_contrast(background + span, stats, target_contrast=20.)
    np.testing.assert_allclose(result['equalized'] - background, 20.)
    np.testing.assert_allclose(result['gain'], [2., 1., .5])
    assert not result['gain_limited'].any()


def test_missing_or_flat_estimates_retain_raw_values_and_source_missingness():
    values = np.array([15., 3., 12., np.nan])
    stats = dict(local_low=np.array([np.nan, 3., 3., 3.]),
                 local_high=np.array([np.nan, 3., 3., 30.]))
    result = equalize_surface_contrast(values, stats, target_contrast=20.)
    np.testing.assert_array_equal(result['equalized'], values)
    np.testing.assert_array_equal(result['gain'], [1., 1., 1., np.nan])
    assert not result['correction_eligible'].any()


def test_gain_bounds_and_strength_zero_identity():
    values = np.array([11., 110., 20.])
    stats = dict(local_low=np.full(3, 10.), local_high=values.copy())
    result = equalize_surface_contrast(values, stats, target_contrast=10., gain_limits=(.5, 3.))
    np.testing.assert_allclose(result['gain'], [3., .5, 1.])
    np.testing.assert_array_equal(result['gain_limited'], [True, True, False])
    identity = equalize_surface_contrast(values, stats, target_contrast=10., strength=0.)
    np.testing.assert_array_equal(identity['equalized'], values)
    np.testing.assert_array_equal(identity['gain'], 1.)


def test_partial_strength_and_inverse_with_saved_background_and_gain():
    values = np.array([8., 10., 12., 25., 45.])
    stats = dict(local_low=np.full(5, 10.), local_high=np.full(5, 30.))
    result = equalize_surface_contrast(values, stats, target_contrast=40., strength=.5)
    np.testing.assert_allclose(result['gain'], 1.5)
    recovered = result['equalized'] + (1 / result['gain'] - 1) * np.maximum(result['equalized'] - result['background'], 0.)
    np.testing.assert_allclose(recovered, values)


def test_positive_affine_intensity_calibration():
    values = np.array([8., 10., 12., 25., 45.])
    stats = dict(local_low=np.full(5, 10.), local_high=np.full(5, 30.))
    original = equalize_surface_contrast(values, stats, target_contrast=40.)
    transformed = equalize_surface_contrast(3 * values + 100,
        {key: 3 * field + 100 for key, field in stats.items()}, target_contrast=120.)
    np.testing.assert_allclose(transformed['equalized'], 3 * original['equalized'] + 100)
    np.testing.assert_allclose(transformed['gain'], original['gain'])


def test_common_reference_uses_area_weights_and_ignores_flat_missing_neighborhoods():
    statistics = [dict(local_low=np.zeros(4), local_high=np.array([10., 20., 0., np.nan]),
                       vertex_area_um2=np.array([1., 3., 10., 10.]))]
    # Cumulative weight midpoints for the valid spans are .125 and .625.
    assert surface_contrast_reference(statistics, percentile=50.) == pytest.approx(17.5)
    with pytest.raises(ValueError, match='no supported positive'):
        surface_contrast_reference([dict(local_low=np.ones(2), local_high=np.ones(2), vertex_area_um2=np.ones(2))])


@pytest.mark.parametrize('kwargs', [dict(target_contrast=0.), dict(target_contrast=np.nan),
                                    dict(target_contrast=1., strength=1.1),
                                    dict(target_contrast=1., gain_limits=(0., 4.)),
                                    dict(target_contrast=1., gain_limits=(2., 4.))])
def test_invalid_controls_rejected(kwargs):
    with pytest.raises(ValueError):
        equalize_surface_contrast(np.ones(2), dict(local_low=np.zeros(2), local_high=np.ones(2)), **kwargs)
