import numpy as np
import pytest

from organograph.crypt_morphology.elliptical_unevenness import (
    UnevennessConfig, contour_ellipse_deviation, mesh_elliptical_unevenness, section_ellipse_deviation)
from organograph.crypt_morphology.unevenness_study import synthetic_mesh, swept_frame
from organograph.crypt_morphology.shape_descriptors import SectionTopology


def test_ellipse_error_converges_and_does_not_call_flatness_lumpiness():
    scores = []
    for n in [48, 96, 192]:
        t = np.arange(n)*2*np.pi/n
        score = contour_ellipse_deviation(np.column_stack([2*np.cos(t), .5*np.sin(t)]))['rms']
        scores.append(score)
    assert scores[2] < scores[1] / 3 < scores[0] / 9
    assert scores[-1] < 5e-5


def test_contour_pose_scale_winding_and_subdivision():
    t = np.arange(128)*2*np.pi/128
    radius = 1+.12*np.cos(3*t)
    p = np.column_stack([radius*np.cos(t), .6*radius*np.sin(t)])
    score = contour_ellipse_deviation(p)['rms']
    q = np.array([[.6, -.8], [.8, .6]])
    other = contour_ellipse_deviation((7*p@q+[4, 2])[::-1])['rms']
    split = np.stack([p, .83*p+.17*np.roll(p, -1, axis=0)], axis=1).reshape(-1, 2)
    assert other == pytest.approx(score, abs=1e-12)
    assert contour_ellipse_deviation(split)['rms'] == pytest.approx(score, abs=1e-10)


@pytest.mark.parametrize('lobes', [3, 5])
def test_known_lobes_increase_monotonically(lobes):
    scores = []
    for amplitude in [0., .02, .05, .1, .2]:
        v, f, b = synthetic_mesh('lobed', amplitude=amplitude, lobes=lobes)
        m, _, _ = mesh_elliptical_unevenness(v, f, b)
        assert m['status'] == 'complete'
        scores.append(m['elliptical_unevenness'])
    assert np.all(np.diff(scores) > 0)
    assert scores[-1] > .03


@pytest.mark.parametrize('kind', ['elliptical', 'lean', 'sheared_bend', 'axial_ripples'])
def test_elliptical_section_controls_remain_low(kind):
    v, f, b = synthetic_mesh(kind, rings=48, sectors=192)
    m, _, _ = mesh_elliptical_unevenness(v, f, b)
    assert m['elliptical_unevenness'] < 1e-3


def test_open_sections_are_excluded_with_visible_coverage():
    v, f, b = synthetic_mesh('nonplanar')
    m, rows, _ = mesh_elliptical_unevenness(v, f, b)
    assert 0 < m['weight_coverage'] < 1
    assert any(r['status'] == 'excluded' and 'open boundary' in r['reason'] for r in rows)
    strict, _, _ = mesh_elliptical_unevenness(v, f, b, config=UnevennessConfig(minimum_weight_coverage=1.))
    assert np.isnan(strict['elliptical_unevenness'])
    assert strict['status'] == 'insufficient_coverage'


def test_mesh_score_pose_scale_invariance_and_s_direction():
    v, f, b = synthetic_mesh('lobed', amplitude=.15)
    m, rows, _ = mesh_elliptical_unevenness(v, f, b)
    rotation = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    other, _, _ = mesh_elliptical_unevenness(5*v@rotation+[4, 8, 9], f[:, ::-1], b[::-1])
    assert other['elliptical_unevenness'] == pytest.approx(m['elliptical_unevenness'], abs=1e-10)
    # Added lobes vanish toward the deep pole and increase toward the opening.
    assert rows[0]['s'] == pytest.approx(.1) and rows[-1]['s'] == pytest.approx(.9)
    assert rows[-1]['score'] > rows[0]['score']


def test_invalid_contours_are_not_silently_fitted():
    with pytest.raises(ValueError):
        contour_ellipse_deviation([[0, 0], [1, 1], [0, 1], [1, 0]])


def test_curved_tube_known_normal_sections_are_elliptical():
    v, f, b = synthetic_mesh('swept_bend', amplitude=.9, rings=48, sectors=192)
    measured, _, _ = mesh_elliptical_unevenness(v, f, b)
    centers, normals, _ = swept_frame(np.linspace(.1, .9, 9), .9)
    topology = SectionTopology(f)
    scores = [section_ellipse_deviation(topology.section(v, c, n, 2.))[0]['rms'] for c, n in zip(centers, normals)]
    assert max(scores) < 2e-4
    assert measured['elliptical_unevenness'] < .002
