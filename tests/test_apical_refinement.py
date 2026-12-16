"""Physical controls for the three changes in Bcat notebook 25."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from organograph.mesh import apical_alignment as align
from organograph.projection import apical_refinement as refine, membrane_sheets as sheets


@pytest.fixture(scope='module')
def examples():
    script = Path(__file__).resolve().parents[1]/'scripts/check_bcat_refinement.py'
    spec = importlib.util.spec_from_file_location('controls', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reliable_texture_gets_longer_band_and_dim_interval_shortens_it(examples):
    s, _, raw, pts, _, _ = examples.wall(0.,0.)
    long = refine.adaptive_band(s, raw, pts, raw[:, 8])
    dim = raw.copy()
    dim[:, 12:] = 900.
    short = refine.adaptive_band(s, dim, pts, raw[:, 8])
    assert np.median(long['width']) >= 3.
    assert np.median(short['width']) <= 2.
    for values, band in [(raw,long),(dim,short)]:
        assert band['measured'].all()
        for i in range(0,len(values),137):
            j = int(4*band['start'][i])
            n = int(4*band['width'][i])
            x = values[i, j:j+n+1]
            np.testing.assert_allclose(band['mean'][i], np.mean(.5*(x[:-1]+x[1:])), rtol=1.e-6)


def test_no_band_through_missing_data_or_mask_exit(examples):
    s, vol, raw, pts, _, _ = examples.wall(.1,.2)
    raw[:10] = np.nan
    raw[10:20, 6:] = np.nan
    result = refine.adaptive_band(s, raw, pts, raw[:, 8])
    assert not result['measured'][:10].any()
    assert np.isnan(result['width'][:10]+result['mean'][:10]).all()
    assert not result['measured'][10:20].any()
    vol['labels'][21] = 0
    sampled, tracks = refine.joint_tracks(s, vol, raw, pts, raw[:, 8])
    np.testing.assert_allclose(tracks[:, 0], pts[:, 0])
    assert np.isnan(sampled[:, 15:]).all()
    assert np.isnan(sampled[:10]).all()
    assert np.isfinite(tracks).all()


def test_parameter_checks_and_exact_disabled_control(examples):
    for kw in [dict(max_width=.9),dict(min_width=2.,max_width=1.),dict(iterations=-1),
               dict(persistence=np.nan),dict(min_start=.2)]:
        with pytest.raises(ValueError):
            refine.Parameters(**kw)
    s, vol, raw, pts, _, _ = examples.wall(.2,.3)
    unchanged = refine.joint_tracks(s, vol, raw, pts, raw[:, 8], refine.Parameters(iterations=0))
    for base, same in zip((raw,pts), unchanged):
        np.testing.assert_array_equal(base, same)
    with pytest.raises(ValueError):
        refine.adaptive_band(s, raw[:, :11], pts[:, :6], raw[:, 8])


def test_known_tilt_bend_and_hidden_interval(examples):
    table = examples.benchmark().set_index(['case','method'])
    assert table.loc[('straight','joint'),'rmse_um'] < .01
    for case in ('tilt','bulge','dim interval'):
        x = table.loc[case]
        assert x.loc['joint','rmse_um'] < .65*x.loc['initial','rmse_um']
        assert x.loc['joint','middle_um'] < .7*x.loc['initial','middle_um']


def test_bidirectional_fit_retains_both_anchors_and_handles_failed_returns(examples):
    _, vol, _, pts, ridge, _ = examples.wall(.22,0.)
    x = pts[ridge][:48]
    n = len(x)
    field = dict(cycle_error_um=np.r_[np.nan,np.zeros(n-1)], cycle_steps=np.full(n,16),
                 cycle_forward=x, cycle_backward=x[:, ::-1])
    fit = sheets.fit(vol, field, refine.Parameters())
    assert len(fit['ids']) == n-1 and fit['accepted'].all()
    forward = x[1:]
    np.testing.assert_allclose(fit['fitted'][:, [0,-1]], forward[:, [0,-1]], atol=1.e-6)
    assert np.max(np.linalg.norm(fit['fitted']-fit['initial'],axis=2)) <= .851
    field['cycle_error_um'][:] = np.nan
    assert not len(sheets.fit(vol,field,refine.Parameters())['ids'])


def test_spherical_sheet_and_inferred_tube(examples):
    rec, vol, basal = examples.lumen()
    mesh, info = align.align(rec,vol,basal)
    np.testing.assert_array_equal(rec['sample_faces'], mesh['sample_faces'])
    locked = rec['provenance'] == 3
    np.testing.assert_allclose(rec['sample_xyz'][locked],mesh['sample_xyz'][locked])
    assert info['min_area_ratio'] > .5 and info['min_clearance'] > 0.
    assert np.max(abs(info['shift'])) <= .7
    check = examples.sphere_check()
    assert check['after_um'] < .4*check['before_um']
    # The single bright speck cannot provide an anchor.
    idx = np.argmax(rec['vertices'][:,0])
    assert info['trust'][idx] == 0.


def test_uniform_image_leaves_mesh_fixed(examples):
    rec,vol,basal = examples.lumen(flat=True)
    mesh, info = align.align(rec,vol,basal)
    np.testing.assert_array_equal(rec['vertices'],mesh['vertices'])
    assert not info['trust'].any()
    with pytest.raises(ValueError):
        align.align(rec,vol,basal,limit=1.5)


def test_intersecting_triangles():
    a = [[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]
    b = [[.2,.2,-.4],[.2,.2,.4],[.5,.4,.4]]
    assert align._collisions(np.array([a,b])) == 1
    assert not align._collisions(np.array([a,np.add(b,2.)]))


def test_full_wall_bend_with_hidden_middle(examples):
    for _, block in examples.bridge_check().groupby('dim'):
        result = block.set_index('method')
        for metric in ('rmse_um', 'center_um'):
            assert result.loc['fitted',metric] < result.loc['hidden',metric] < result.loc['initial',metric]


def test_physical_bound_after_resampling(examples):
    s, vol, raw, pts, _, _ = examples.wall(.22,.3)
    p = refine.Parameters(max_shift=.12)
    _, adjusted = refine.joint_tracks(s, vol, raw, pts, raw[:,8], p)
    delta = np.linalg.norm(adjusted-pts, axis=2)
    assert .05 < delta.max() <= p.max_shift+1.e-6
    np.testing.assert_array_equal(adjusted[:,0], pts[:,0])

