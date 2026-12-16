"""Numerical, imaging and baseline checks for Bcat notebook 24."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from organograph.projection import lateral as lat, lateral_nuclei as nuclei, lateral_surface as surf
from test_projection_study import plane


@pytest.fixture(scope='module')
def examples():
    script = Path(__file__).resolve().parents[1]/'scripts/check_bcat_lateral.py'
    spec = importlib.util.spec_from_file_location('synthetic', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_known_wall_and_nucleus_displacements(examples):
    results = examples.benchmark().set_index(['case', 'direction'])
    for case in ('tilt', 'bend', 'dim gap'):
        q = results.loc[case]
        assert q.loc['both', 'wall_rmse_um'] < .55*q.loc['geometry', 'wall_rmse_um']
        assert q.loc['guided', 'nucleus_median_um'] < q.loc['previous', 'nucleus_median_um']
    assert results.loc[('vertical','guided'),'nucleus_median_um'] < .15


def test_tensor_ignores_luminal_debris_and_flat_signal(examples):
    _, vol, *_ = examples.example(.3, 0)
    p = lat.Parameters()
    field, signal, _ = lat.local_field(vol, p)
    vol['image'][vol['labels'] == 0] = 0
    clean, clean_signal, _ = lat.local_field(vol, p)
    np.testing.assert_allclose(field, clean)
    np.testing.assert_allclose(signal, clean_signal)
    guide = np.array([[0.,0.,1.], [1.,0.,0.]])
    steer, strength = lat.steer(guide, np.zeros((2,3,3)), 5.)
    np.testing.assert_allclose(steer, guide)
    np.testing.assert_allclose(strength, 0.)


def test_orientation_and_missing_trajectories():
    paths = np.array([[[1.,0.,0.], [1.,0.,1.], [np.nan]*3],
                      [[2.,0.,0.], [np.nan]*3, [np.nan]*3],
                      [[3.,0.,0.], [3.,0.,1.], [3.,0.,2.]]])
    x, d, w = lat.seeds(paths, np.array([.8,.4,0.]), -1)
    np.testing.assert_allclose(x, [[1.,0.,1.]])
    np.testing.assert_allclose(d, [[0.,0.,-1.]])
    np.testing.assert_allclose(w, [.8])
    np.testing.assert_allclose(lat.blend(d.T,-d.T,.7), d.T)
    with pytest.raises(ValueError):
        lat.Parameters(carry=1.2)
    with pytest.raises(ValueError):
        nuclei.Parameters(direction_weight=1.5)


def test_round_trip_checks_distinct_directions_and_mask():
    shape = (24,24,24)
    vol = dict(labels=np.ones(shape,np.uint8), label_id=1,
               spacing_zyx=np.ones(3), origin_xyz=np.zeros(3))
    start = np.array([[8.,8.,12.]])
    p = lat.Parameters(cycle_um=6.)
    field = np.zeros((3, *shape))
    field[2] = 1.
    err = lat.round_trip(start, field, field, field[2], vol, p)
    np.testing.assert_allclose(err, 0., atol=1.e-6)
    tilted = field.copy()
    tilted[0] = .45
    assert lat.round_trip(start, field, tilted, field[2], vol, p)[0] > 2.
    vol['labels'][7] = 0
    assert np.isnan(lat.round_trip(start, field, field, field[2], vol, p)[0])


def _flat():
    mesh = plane(9)
    mesh.v[:,2] = 4.
    record = dict(sample_xyz=mesh.v, sample_faces=mesh.f, normals_xyz=np.tile([0.,0.,1.],(len(mesh.v),1)))
    surface = surf.subdivide(record)
    z,y,x = np.indices((16,16,16))
    vol = dict(labels=np.ones(x.shape,np.uint8), label_id=1, origin_xyz=np.zeros(3),
               spacing_zyx=np.ones(3), image=(2*x+3*y+4*z).astype(np.uint16))
    field = np.zeros((3,18,18,18))
    field[2] = -1.
    return record, surface, vol, field


def test_midpoints_and_exact_masked_quadrature():
    rec, s, vol, field = _flat()
    n = len(s.v)
    np.testing.assert_allclose(s.v[:len(rec['sample_xyz'])],rec['sample_xyz'])
    assert n == 17**2
    raw, xyz = surf.columns(s, vol, field, lat.Parameters())
    np.testing.assert_allclose(xyz[:, 4, 2],6.)
    mean, valid = surf.integrate(raw, np.ones(n), 2*np.ones(n), -1.)
    np.testing.assert_allclose(mean, s.v @ [2.,3.,4.]+8., atol=1.e-5)
    assert valid.all()
    vol['labels'][6] = 0
    missing, _ = surf.columns(s, vol, field, lat.Parameters())
    mean, valid = surf.integrate(missing, np.ones(n)*3, 2*np.ones(n), -1.)
    assert not valid.any() and (mean == -1.).all()


def test_resampling_actually_reads_fluorescence():
    record, surface, volume, _ = _flat()
    n = len(record['sample_xyz'])
    record['tracking'] = dict(mean=np.zeros(n), start=np.ones(n), used_um=np.full(n,2.),
                              trajectory_xyz=np.full((n,4,3),np.nan))
    dense, *_ = surf.dense_reference(surface, record, volume)
    np.testing.assert_allclose(dense[:n], 0.)
    np.testing.assert_allclose(dense[n:], surface.v[n:] @ [2.,3.,4.]+8.)


def test_filter_preserves_missing_data_and_limits():
    _, s, *_ = _flat()
    x,y,_ = s.v.T
    stripe = np.exp(-(x-6.)**2/.25)*(1.+.2*np.sin(6*y))
    stripe[12] = np.nan
    result, coherence, _ = surf.filter_along(s, stripe)
    assert np.array_equal(np.isnan(result), np.isnan(stripe))
    assert np.nanmax(result) <= np.nanmax(stripe) and np.nanmin(result) >= np.nanmin(stripe)
    center = (x==6.) & (y>4.5) & (y<7.5)
    assert np.std(result[center]) < np.std(stripe[center])
    assert np.mean(result[center]) > .8
    assert np.isfinite(coherence).all()


def test_new_path_requires_evidence_and_respects_failures():
    base = dict(exposure=np.full(3,.08), peak=np.ones(3), integral=np.ones(3),
                surface_bcat=np.full(3,.3), xyz=np.array([[0.,0.,0.],[8.,0.,0.],[12.,0.,0.]]),
                reason=np.array(['hit','hit','left tissue']), cycle_um=np.zeros(3), change_um=np.zeros(3))
    proposed = dict(base, exposure=np.zeros(3), xyz=np.array([[1.,0.,0.],[12.,0.,0.],[13.,0.,0.]]),
                    change_um=np.array([1.,4.,1.]))
    np.testing.assert_array_equal(nuclei.choose(base, [proposed], nuclei.Parameters()), [1,0,0])
    np.testing.assert_array_equal(nuclei.choose(base, [base], nuclei.Parameters()), [0,0,0])

