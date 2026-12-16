"""Coupled, end-constrained Bcat ridge paths through the epithelial wall."""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree

from . import lateral
from .apical_refinement import _resample, _step_system
from .membrane_tracking import _basis


def _rescale(paths, steps, fraction):
    """Use a common fractional depth to couple tracks of different lengths."""
    depth = steps[:, None]*fraction
    j = np.maximum(0, np.ceil(depth).astype(int)-1)
    i = np.arange(len(paths))[:, None]
    return paths[i, j]+(depth-j)[..., None]*(paths[i, j+1]-paths[i, j])


def _neighbors(paths):
    """Only share offsets between tracks that stay nearby across the wall."""
    a, b = cKDTree(paths[:, 0]).query_pairs(1.7, output_type='ndarray').T
    dist = np.linalg.norm(paths[a, ::4]-paths[b, ::4], axis=2)
    w = np.exp(-.5*np.mean(dist**2, axis=1))*(dist.max(axis=1) < 3.)
    n = len(paths)
    graph = coo_matrix((np.r_[w,w], (np.r_[a,b], np.r_[b,a])), shape=(n,n)).tocsr()
    graph.setdiag(1.)
    return diags(1./np.asarray(graph.sum(axis=1)).ravel()) @ graph


def fit(volume, field, p, *, hide_middle=False):
    """Refine completed forward trajectories, retaining both physical anchors.

    The return leg informs tangent agreement. It is an independent prediction,
    so a large mismatch must not drag one membrane to a different cell.
    """
    ids = np.flatnonzero(np.isfinite(field['cycle_error_um']) & (field['cycle_steps'] >= 4))
    t = np.linspace(0., 1., 33)
    steps = field['cycle_steps'][ids]
    start = _rescale(field['cycle_forward'][ids], steps, t).astype(np.float32)
    reverse = _rescale(field['cycle_backward'][ids], steps, 1.-t).astype(np.float32)
    if not len(ids):
        return dict(ids=ids, initial=start, fitted=start.copy(), accepted=np.zeros(0, bool))
    neighbors = _neighbors(start)
    # Both ends are fixed. Eliminate the last unknown from the free-end inverse.
    solve, spatial, d = _step_system(len(t), bend=9.)
    solve -= np.outer(solve[:, -1], solve[-1])/solve[-1, -1]
    solve[-1] = 0.
    heading = lateral.unit(np.gradient(start, axis=1))
    axes = _basis(heading.reshape(-1, 3)).reshape(len(ids), len(t), 2, 3).astype(np.float32)
    velocity = np.diff(start, axis=1)
    other = lateral.unit(np.diff(reverse, axis=1))
    agreement = np.clip(lateral.dot(lateral.unit(velocity), other), 0., 1.)**4
    trust = np.exp(-np.sum((start[:, :-1]-reverse[:, :-1])**2, axis=2)/2.5**2)
    diff = other*np.linalg.norm(velocity, axis=2, keepdims=True)-velocity
    prior = .45*d.T@((agreement*trust)[..., None]*diff)
    # Penalize curvature of the physical path itself as well as the offsets.
    prior[:, 1:-1] += .35*np.diff(start, n=2, axis=1)
    offset = np.zeros_like(start)
    for _ in range(p.iterations):
        center = start+offset
        force = np.zeros_like(offset)
        for axis in axes.transpose(2, 0, 1, 3):
            high = np.log1p(_resample(volume, center+.35*axis))
            low = np.log1p(_resample(volume, center-.35*axis))
            force += axis*np.nan_to_num(high-low)[..., None]
        if hide_middle:
            force[:, (t >= .4) & (t <= .6)] = 0.
        # Smooth the data term as well as the offsets, reducing the
        # tendency for two trajectories to chase the same local maximum.
        force = .55*force+.45*(neighbors @ force.reshape(len(ids), -1)).reshape(force.shape)
        force /= np.maximum(1., np.linalg.norm(force, axis=2, keepdims=True)/.26)
        near = (neighbors @ offset.reshape(len(ids), -1)).reshape(offset.shape)
        offset = solve @ (offset+force+spatial@near+prior)
        offset -= lateral.dot(offset, heading)[..., None]*heading
        offset /= np.maximum(1., np.linalg.norm(offset, axis=2, keepdims=True)/max(1.e-9, p.max_shift))
    fitted = start+offset if p.max_shift else start.copy()
    # Do not let a refinement jump across a non-tissue gap or reverse.
    accepted = lateral.dot(np.diff(fitted, axis=1), velocity) > .25*lateral.dot(velocity, velocity)
    accepted = accepted.all(axis=1)
    for x in (start, fitted):
        accepted &= np.isfinite(_resample(volume, x)).all(axis=1)
        accepted &= np.isfinite(_resample(volume, .5*(x[:, :-1]+x[:, 1:]))).all(axis=1)
    fitted[~accepted] = start[~accepted]
    return dict(ids=ids, initial=start, fitted=fitted, accepted=accepted)


def votes(volume, field, tracks, params):
    """Rasterize reliable fitted tangents only. No basal intensities are transferred."""
    keep = tracks['accepted']
    paths = tracks['fitted'][keep]
    trust = np.exp(-(field['cycle_error_um'][tracks['ids'][keep]]/params.cycle_tolerance_um)**2)
    shape = field['direction'].shape[1:]
    if not len(paths):
        return np.zeros_like(field['direction']), np.zeros(shape, np.float32)
    coords = np.rint((paths-volume['origin_xyz'])[..., ::-1]/params.grid_um+1).astype(int)
    index = np.ravel_multi_index(coords.reshape(-1, 3).T, shape, mode='clip')
    heading = lateral.unit(np.gradient(paths, axis=1)).reshape(-1, 3)
    return lateral._vote_grid(shape, index, heading, np.repeat(trust, paths.shape[1]), 1./params.grid_um)

