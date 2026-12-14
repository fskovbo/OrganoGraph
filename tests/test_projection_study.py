"""Known geometry, image features, and leave-one-out separation for Bcat 11."""
from types import SimpleNamespace
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from organograph.projection import boundary_quality as quality
from organograph.projection.binarize import local_surface_statistics
from organograph.projection.layer_flow import pair_flow
from organograph.projection.tracked_bands import (
    STARTS, SearchParameters, band_means, build_tracks, coherent_velocity, select_bands,
)
from organograph.segmentation.bcat import SurfaceGraph


def plane(count=11):
    y, x = np.indices((count, count))
    v = np.c_[4.+x.ravel()*.5, 4.+y.ravel()*.5, np.zeros(count*count)]
    i = np.arange(count**2).reshape(count,count)[:-1, :-1].ravel()
    f = np.r_[np.c_[i,i+1,i+count+1],np.c_[i,i+count+1,i+count]]
    return SimpleNamespace(v=v, f=f)


def test_same_percentiles_for_multiple_projections_and_original_method():
    mesh = plane()
    rng = np.random.default_rng(42)
    data = rng.uniform(size=(len(mesh.v), 3))
    data[:7] = np.nan
    low, high = quality.local_limits(SurfaceGraph(mesh), data)
    for j in range(data.shape[1]):
        expected = local_surface_statistics(mesh,data[:,j])
        np.testing.assert_allclose(low[:,j], expected['local_low'])
        np.testing.assert_allclose(high[:,j], expected['local_high'])
    data[0, 0] = 0.
    with pytest.raises(ValueError):
        quality.local_limits(SurfaceGraph(mesh), data)


def test_distinguishes_narrow_line_broad_line_gap_and_junction():
    ring = np.zeros((3,12,4), float)
    ring[:,[0,6],:3] = 1.
    ring[:,3,0] = ring[:,9,0] = [.5,.1,0.]
    ring[:,3,1] = ring[:,9,1] = [.85,.5,0.]
    ring[:,[0,4,8],3] = 1.
    features = quality.structures(np.array([1.,1.,0.,1.]), ring)
    np.testing.assert_allclose(features['width'][:2], [1.5, 3.])
    np.testing.assert_array_equal(features['gap'], [False,False,True,False])
    np.testing.assert_allclose(features['junction'], [0.,0.,0.,1.])
    bright = np.zeros(121, bool)
    bright[0] = True
    bright[40:100] = True
    assert np.flatnonzero(quality.isolated(SurfaceGraph(plane()), bright)).tolist() == [0]


def test_short_tracks_stop_at_first_failure_and_reweight_only_the_prefix():
    x = np.array([[[10., 20., 1000., 5000.]]])
    bank = dict(layer_um=.5, raw=x*.8, aligned=x, texture=np.ones_like(x), loss=np.zeros_like(x),
                quality=np.full_like(x,.6))
    bank['loss'][0,0,2] = .025
    full = band_means(bank, SearchParameters(partial=False), 2.)
    np.testing.assert_allclose(full['mean'], bank['raw'].mean())
    result = band_means(bank, SearchParameters(), 2.)
    assert result['size'].item() == 2 and result['partial'].item()
    assert 10. < result['mean'].item() < 15.
    relaxed = band_means(bank, SearchParameters(max_loss=.05), 2.)
    np.testing.assert_allclose(relaxed['mean'], x.mean())


def test_coherence_respects_axis_and_junctions():
    s = SurfaceGraph(plane(5))
    n = np.tile([0.,0.,-1.], (25,1))
    v = np.zeros((1,25,3))
    v[0,12,0] = 1.
    ones = np.ones((1,25))
    flow = dict(velocity=v, across=np.tile([1.,0.,0.],(1,25,1)), before=ones, after=ones,
                texture=ones, rank=ones*0, error=ones*0)
    assert 0. < coherent_velocity(s,n,flow,0,1.)[12,0] < 1.
    flow['rank'][0,12] = 1.
    assert coherent_velocity(s,n,flow,0,1.)[12,0] == 1.
    flow['rank'][0,12] = 0.
    flow['across'][0,12] = [0.,1.,0.]
    assert coherent_velocity(s,n,flow,0,1.)[12,0] == 1.


def test_joint_depth_width_and_fallback_choose_actual_samples():
    s = SurfaceGraph(plane(5))
    shape = (25, len(STARTS))
    options = {w:dict(score=np.full(shape, .1), confidence=np.ones(shape),
                      mean=np.full(shape, w), size=np.full(shape, int(w*2)),
                      partial=np.zeros(shape,bool), tracked=np.ones(shape,bool)) for w in (1.,2.,4.)}
    options[4.]['score'][:, 7] = .95
    for option in options.values():
        option['score'][0] = np.nan
    p = SearchParameters(smooth_um=.1)
    result = select_bands(s, options, np.full(25, 99.), p)
    assert result['fallback'][0] and result['mean'][0] == 99. and not result['tracked'][0]
    np.testing.assert_allclose(result['start'][1:], STARTS[7])
    np.testing.assert_allclose(result['used_um'][1:], 4.)


def test_composition_tracks_known_tilt_and_stops_before_missing_label():
    mesh = plane(9)
    n = np.tile([0.,0.,-1.], (len(mesh.v),1))
    z, y, x = np.indices((42, 63, 63))
    depths = np.arange(0.,10.25,.25)
    def line(x,z):
        return 200. + 1200.*np.exp(-.5*((x-6.-.4*(z-3.25))/.55)**2)
    image = line(.2*x,.25*z)
    labels = np.ones_like(image,dtype=np.uint8)
    labels[23] = 0
    data = dict(mesh=mesh, image=image, labels=labels, label_id=1, normals=n, offsets=depths,
                profiles=line(mesh.v[:,0,None],depths), origin_xyz=[0.,0.,0.], spacing_zyx=[.25,.2,.2])
    flow = pair_flow(**data)
    paths = build_tracks(SurfaceGraph(mesh), data, flow, 0.)
    offset = paths['displacement'][40,4]
    np.testing.assert_allclose(offset[:4,0], [0.,.2,.4,.6], atol=.06)
    assert np.isnan(offset[5:]).all()
    assert paths['aligned'][40,4,:4].mean() > paths['raw'][40,4,:4].mean()


def test_holdout_choice_does_not_depend_on_own_scores():
    path = Path(__file__).parents[1]/'scripts/run_bcat_projection_study.py'
    spec = importlib.util.spec_from_file_location('study',path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    rows = []
    for name in ['a','b','c']:
        for method,score in [('first',1.),('second',2.)]:
            rows.append(dict(organoid=name,method=method,contrast_pct=score,width_um=3-score,
                             continuity_pct=score,junction_pct=score,isolated_pct=3-score))
    table = pd.DataFrame(rows)
    before = study.rank_trials(table,['first','second'])[2]
    table.loc[:1,'method'] = ['second','first']
    after = study.rank_trials(table,['first','second'])[2]
    assert before['a'] == after['a'] == 'second'
