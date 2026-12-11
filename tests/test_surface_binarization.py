from types import SimpleNamespace

import numpy as np
import pytest

from organograph.projection.binarize import local_surface_statistics, binarize_local_contrast


def grid(n=9, spacing=1.):
    y, x = np.indices((n, n))
    v = np.column_stack([x.ravel(), y.ravel(), np.zeros(n * n)]) * spacing
    a = (y[:-1, :-1] * n + x[:-1, :-1]).ravel()
    f = np.concatenate([np.column_stack([a, a + 1, a + n + 1]),
                        np.column_stack([a, a + n + 1, a + n])])
    return SimpleNamespace(v=v, f=f)


def test_gain_and_offset_invariance_and_unchanged_inputs():
    mesh = grid()
    values = 10 + (np.arange(len(mesh.v)) % 7) ** 2
    before = values.copy(), mesh.v.copy(), mesh.f.copy()
    a = local_surface_statistics(mesh, values, radius_um=3., min_valid_vertices=3)
    b = local_surface_statistics(mesh, 4 * values + 100, radius_um=3., min_valid_vertices=3)
    pa = binarize_local_contrast(values, a, min_relative_contrast=0.)
    pb = binarize_local_contrast(4 * values + 100, b, min_relative_contrast=0.)
    np.testing.assert_array_equal(pa['binary'], pb['binary'])
    np.testing.assert_allclose(pb['threshold'], 4 * pa['threshold'] + 100)
    np.testing.assert_allclose(pa['normalized_contrast'], pb['normalized_contrast'])
    for now, original in zip((values, mesh.v, mesh.f), before):
        np.testing.assert_array_equal(now, original)


def test_nearby_disconnected_surfaces_do_not_share_context():
    base = grid(4)
    v = np.vstack([base.v, base.v + [0, 0, .01]])
    mesh = SimpleNamespace(v=v, f=np.vstack([base.f, base.f + len(base.v)]))
    values = np.r_[np.full(16, 10.), np.full(16, 1000.)]
    p = local_surface_statistics(mesh, values, radius_um=20.)
    np.testing.assert_array_equal(p['local_low'], values)
    np.testing.assert_array_equal(p['local_high'], values)
    np.testing.assert_array_equal(binarize_local_contrast(values, p)['binary'], 0.)


def test_slowly_varying_illumination_preserves_synthetic_ridges():
    mesh = grid(41, .5)
    x, y = mesh.v[:, :2].T
    distance = np.minimum(np.abs((x + 3) % 6 - 3), np.abs((y + 3) % 6 - 3))
    reference = 100 + 400 * np.exp(-.5 * (distance / .45) ** 2)
    illuminated = reference * (.3 + 1.7 * x / x.max()) + 40 * y / y.max()
    masks = [binarize_local_contrast(values, local_surface_statistics(mesh, values, radius_um=3.))['binary']
             for values in (reference, illuminated)]
    interior = (x > 3) & (x < 17) & (y > 3) & (y < 17)
    assert np.mean(masks[0][interior] == masks[1][interior]) > .95


def test_physical_radius_and_batch_size_invariance():
    mesh = grid()
    values = np.arange(len(mesh.v), dtype=float)
    a = local_surface_statistics(mesh, values, radius_um=3.1, batch_vertices=1)
    b = local_surface_statistics(SimpleNamespace(v=mesh.v * 5, f=mesh.f), values,
                                 radius_um=15.5, batch_vertices=64)
    for key in ('local_low', 'local_median', 'local_high', 'observed_area_fraction'):
        np.testing.assert_allclose(a[key], b[key])


def test_area_weighted_quantiles_not_vertex_counts():
    # Two triangles of areas 1 and 4 sharing an edge: unequal vertex areas.
    mesh = SimpleNamespace(v=np.array([[0., 0, 0], [2, 0, 0], [0, 1, 0], [0, -4, 0]]),
                           f=np.array([[0, 1, 2], [1, 0, 3]]))
    values = np.array([10., 20., 30., 100.])
    p = local_surface_statistics(mesh, values, radius_um=20., min_valid_vertices=1)
    weights = np.array([5., 5., 1., 4.]) / 3
    expected = np.interp([.1, .5, .9], (np.cumsum(weights) - weights / 2) / weights.sum(), values)
    np.testing.assert_allclose(p['vertex_area_um2'], weights)
    for key, value in zip(('local_low', 'local_median', 'local_high'), expected):
        np.testing.assert_allclose(p[key], value)


def test_missing_values_and_inadequate_support_stay_unknown():
    mesh = grid()
    values = np.full(len(mesh.v), np.nan)
    values[40] = 100.
    p = local_surface_statistics(mesh, values, radius_um=3., min_valid_vertices=1)
    assert 0 < p['observed_area_fraction'][40] < .5
    assert np.isnan(binarize_local_contrast(values, p)['binary']).all()
    values[:] = np.nan
    p = local_surface_statistics(mesh, values)
    assert np.isnan(binarize_local_contrast(values, p)['binary']).all()


def test_flat_regions_and_threshold_ties_are_zero():
    values = np.array([10., 10., 0., 20., np.nan])
    stats = dict(local_low=np.array([0., 10., 0., 0., np.nan]),
                 local_median=np.array([10., 10., 0., 10., np.nan]),
                 local_high=np.array([20., 10., 0., 20., np.nan]))
    p = binarize_local_contrast(values, stats, min_relative_contrast=0.)
    np.testing.assert_array_equal(p['binary'], [0., 0., 0., 1., np.nan])


def test_relative_contrast_floor_suppresses_flat_noise_without_forcing_foreground():
    values = np.array([100.02, 105., 200.])
    stats = dict(local_low=np.full(3, 100.), local_median=np.full(3, 100.01),
                 local_high=np.full(3, 100.02))
    p = binarize_local_contrast(values, stats, min_relative_contrast=.1)
    np.testing.assert_array_equal(p['binary'], 0.)
    np.testing.assert_array_equal(p['low_contrast'], True)


@pytest.mark.parametrize('kwargs', [dict(radius_um=0), dict(percentiles=(90, 10)),
                                    dict(min_valid_area_fraction=0), dict(batch_vertices=0)])
def test_invalid_local_controls_rejected(kwargs):
    mesh = grid()
    with pytest.raises(ValueError):
        local_surface_statistics(mesh, np.ones(len(mesh.v)), **kwargs)
