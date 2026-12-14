"""Local depth selection against known inward-normal profiles."""
from types import SimpleNamespace

import numpy as np
import pytest

from organograph.projection.adaptive import (
    _ridge_response, _safe_until, _variable_mean, adaptive_projections,
)
from organograph.projection.volume import reduce_surface_profiles
from organograph.segmentation.bcat import SurfaceGraph


def plane(n=29):
    y, x = np.indices((n, n))
    vertices = np.column_stack((x.ravel(), y.ravel(), np.zeros(n*n))) / 2
    a = np.arange(n*n).reshape(n, n)[:-1, :-1].ravel()
    faces = np.r_[np.c_[a, a+1, a+n+1], np.c_[a, a+n+1, a+n]]
    return SimpleNamespace(v=vertices, f=faces), np.tile([0., 0., 1.], (n*n, 1))


def test_integration_uses_interpolated_endpoints_and_requires_full_band():
    depths = np.arange(0., 8.25, .25)
    starts = np.array([1.13, 3., 5.84, 6., 3., 2.98])
    profiles = np.tile(depths**2, (len(starts), 1))
    profiles[1, depths > 5] = np.nan
    profiles[4, depths == 4] = np.nan
    profiles[5, depths < 3] = np.nan
    means = _variable_mean(profiles, depths, starts)
    for i, d in enumerate(starts[:4]):
        ref = reduce_surface_profiles(profiles[i:i+1], depths, min_depth_um=d, max_depth_um=d+2)
        assert means[i] == pytest.approx(ref["mean"][0])
    assert np.isnan(means[4:]).all()


def test_no_local_contrast_or_missing_profile_falls_back_to_fixed_band():
    mesh, normals = plane()
    depths = np.arange(0., 8.25, .25)
    profiles = np.tile(100 + depths, (len(mesh.v), 1))
    profiles[0] = np.nan
    fields, _ = adaptive_projections(mesh, profiles, depths, normals)
    for method in ("contrast", "ridge"):
        result = fields[method]
        assert result["fallback"].all()
        assert (result["confidence"] == 0).all()
        assert (result["start"] == 3.).all()
        assert np.isnan(result["mean"][0])
        np.testing.assert_allclose(result["mean"][1:], 104.)


@pytest.mark.parametrize("start, sheet", [(1.5, False), (4.5, True)])
def test_selects_lateral_lines_with_missing_or_delayed_basal_sheet(start, sheet):
    mesh, normals = plane()
    depths = np.arange(0., 8.25, .25)
    lines = np.cos(np.pi * mesh.v[:, 0] / 5)**12
    profiles = 100 + 600 * lines[:, None] * ((depths >= start) & (depths <= start+2))
    if sheet:
        profiles[:, depths < start] += 1500
    fields, diagnostic = adaptive_projections(mesh, profiles, depths, normals)
    for method in ("contrast", "ridge"):
        assert not fields[method]["fallback"].any()
        assert np.median(fields[method]["start"]) == pytest.approx(start, abs=.5)
        assert np.ptp(fields[method]["mean"]) > np.ptp(fields["fixed"]["mean"])
    assert np.median(diagnostic["persistence"][:, diagnostic["starts_um"] == start]) > 0


def test_ridge_needs_continuation_and_folded_normals_are_rejected():
    mesh, normals = plane()
    graph = SurfaceGraph(mesh)
    center = len(mesh.v)//2
    values = np.zeros((len(mesh.v), 2))
    values[center, 0] = 100.
    values[mesh.v[:, 0] == mesh.v[center, 0], 1] = 100.
    response = _ridge_response(graph, normals, values, flank=1.5)
    assert response[center, 0] == 0
    assert response[center, 1] > 50
    normals[center] = [1., 0., 0.]
    limit = _safe_until(graph, normals, [.25, .5, .75])
    assert limit[center] == .5
    assert np.isinf(limit[0])
