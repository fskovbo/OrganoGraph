"""Refine coupled apical Bcat tracks and integrate contiguous tissue samples.

All positions are XYZ in micrometres. The trajectory nodes are 0.5 µm
apart. The quadrature also samples each intermediate quarter-micron.
"""
from dataclasses import dataclass

import numpy as np

from . import lateral_surface as surf
from .lateral import dot, unit
from .membrane_tracking import _basis, _folded_tracks


@dataclass(frozen=True)
class Parameters:
    min_start: float = .5
    max_start: float = 3.5
    min_width: float = 1.
    max_width: float = 4.
    persistence: float = .40
    iterations: int = 5
    max_shift: float = .85

    def __post_init__(self):
        bands = [self.min_start, self.max_start, self.min_width, self.max_width]
        if (not np.isfinite(list(vars(self).values())).all()
                or any(2*x != round(2*x) for x in bands)
                or not (0 <= self.min_start <= self.max_start and 1 <= self.min_width <= self.max_width)
                or not (0 <= self.persistence <= 1 and 0 <= self.max_shift <= 1.5)
                or not isinstance(self.iterations, int) or self.iterations < 0):
            raise ValueError('Check half-micron bounds, persistence and tracking parameters')


def _operator(s, reference=None):
    weights = np.ones(len(s.edges)) if reference is None else .12+surf.ridge_weights(s, reference)[0]
    return surf._mean_operator(s, weights).astype(np.float32)


def _smooth(s, op, data, sigma):
    steps = max(1, round(2*sigma**2/(.75*np.mean(s.length**2))))
    return surf._diffuse(op, data.astype(np.float32), steps)


def _texture(s, op, image):
    """Residual log fluorescence and its local RMS above a noise floor."""
    mask = np.isfinite(image).astype(np.float32)
    x = np.log1p(np.nan_to_num(image).clip(0))
    support = _smooth(s, op, mask, 1.)
    high = (x-_smooth(s, op, x, 1.)/support.clip(.01))*mask
    scale = np.sqrt(_smooth(s, op, high**2, 1.) + .055**2)
    return high, scale, support


def persistence(s, raw, points):
    """How well do local patterns persist over each overlapping 1 µm span?"""
    op = _operator(s)
    x, rms, support = _texture(s, op, raw[:, ::2])
    similarity = _smooth(s, op, x[:, :-2]*x[:, 2:], 1.)/(rms[:, :-2]*rms[:, 2:])
    # Downweight sudden changes of heading and compression of nearby tracks.
    d = unit(np.diff(points, axis=1))
    turn = np.linalg.norm(d[:, 1:]-d[:, :-1], axis=2)
    a, b = s.edges.T
    strain = np.zeros_like(support)
    degree = np.bincount(s.edges.ravel())
    for k in range(1, points.shape[1]):
        spacing = np.linalg.norm(points[a, k]-points[b, k], axis=1)/s.length
        w = np.clip((.85-spacing)/.45, 0., 1.)
        strain[:, k] = (np.bincount(a, w, len(degree))+np.bincount(b, w, len(degree)))/degree
    penalty = .32*strain[:, 1:-1] + .42*np.minimum(turn, 1.)
    return (np.clip(similarity, 0., 1.)*np.minimum(support[:, :-2], support[:, 2:])
            - _smooth(s, op, penalty, .7)).clip(0., 1.)


def adaptive_band(s, raw, points, reference, p=Parameters()):
    """Maximize cumulative evidence with a bounded neighborhood preference.

    A sustained ridge adds evidence for each extra half-micron. A weak
    section costs evidence even if it is followed by a bright section.
    Only complete intervals are eligible. No averaging of winning lengths.
    """
    if raw.shape != (len(s.v), 2*points.shape[1]-1) or 4*(p.max_start+p.max_width) >= raw.shape[1]:
        raise ValueError('Provide a full sampled interval for every candidate band')
    score = persistence(s, raw, points)
    op = _operator(s, reference)
    score = _smooth(s, op, score, .8)
    missing = np.cumsum(~np.isfinite(raw), axis=1)
    missing = np.pad(missing, ((0, 0), (1, 0)))
    options, merits = [], []
    for i in range(round(2*p.min_start), round(2*p.max_start)+1):
        for length in range(round(2*p.min_width), round(2*p.max_width)+1):
            evidence = score[:, i:i+length-1]
            ok = missing[:, 2*(i+length)+1] == missing[:, 2*i]
            gain = evidence-p.persistence
            merit = gain.sum(axis=1) + .75*gain.min(axis=1) - .034*max(length-3, 0)**2
            merit -= .16*(i+.5*length-4.5)**2
            options.append((i*.5, length*.5))
            merits.append(np.where(ok, merit, -np.inf))
    bands = np.array(options, np.float32)
    merit = np.column_stack(merits)
    valid = np.isfinite(merit.max(axis=1))
    best = bands[merit.argmax(axis=1)]
    # A truncated penalty keeps a strong local observation in control.
    for _ in range(2):
        near = _smooth(s, op, np.column_stack((best*valid[:, None], valid)), 1.15)
        u, v = (near[:, :2]/near[:, 2:].clip(.01)).T
        cost = .25*np.minimum((u[:, None]-bands[:, 0])**2, 3.)
        cost += .18*np.minimum((v[:, None]-bands[:, 1])**2, 4.)
        best = bands[(merit-cost).argmax(axis=1)]
    mean, measured = surf.integrate(raw, *best.T, np.nan)
    start, width = np.where(valid[:, None], best, np.nan).T
    return dict(mean=mean, start=start, width=width, measured=measured, persistence=score)


def _resample(volume, xyz):
    return surf.fluorescence(volume, xyz.reshape(-1, 3)).reshape(xyz.shape[:2])


def _texture_template(s, raw, original, volume, op):
    """Fixed transverse derivatives for a small-displacement optical flow fit."""
    heading = unit(np.gradient(original, axis=1))
    # If guidance ends, its last direction may be zero. These sites are masked.
    frame = np.where(np.linalg.norm(heading, axis=2, keepdims=True) > .5, heading, s.n[:, None])
    axes = _basis(frame.reshape(-1, 3)).reshape(*heading.shape[:2], 2, 3).astype(np.float32)
    gradient = np.zeros_like(original)
    for axis in axes.transpose(2, 0, 1, 3):
        plus = _resample(volume, original+.32*axis)
        minus = _resample(volume, original-.32*axis)
        diff = np.log1p(plus)-np.log1p(minus)
        gradient += axis*(diff/.64)[..., None]
    high, scale, support = _texture(s, op, raw[:, ::2])
    gradient = np.nan_to_num(gradient)/scale[..., None]
    gradient *= np.isfinite(raw[:, ::2, None])
    texture = high/scale
    # Anchor to the first laterally resolved layers. The deeper layers can
    # also vote, including on the far side of a dim interval.
    depths = np.arange(texture.shape[1])*.5
    # A coherent near-surface pattern is preferable to a later one
    # already displaced by curvature. A diffuse apical sheet is unreliable.
    similar = _smooth(s, op, high[:, :3]*high[:, 2:5], .9)/(scale[:, :3]*scale[:, 2:5])
    early = np.clip((similar-.45)/.35, 0., 1.)*support[:, :3]
    w = np.exp(-.5*((depths-2.)/.65)**2) + .055
    w = np.broadcast_to(w, high.shape).copy()
    w[:, :3] += early*np.array([24., 6., 1.5])
    w = w*support*np.isfinite(raw[:, ::2])*np.clip((scale-.055)/.08, 0., 1.)
    template = (texture*w).sum(axis=1)/w.sum(axis=1).clip(.01)
    return gradient, heading, template[:, None].astype(np.float32)


def _step_system(count, *, bend=2.6):
    """Implicit solve over all depths, with first and second differences."""
    identity = np.eye(count)
    d = np.diff(identity, axis=0)
    curvature = np.diff(d, axis=0)
    # Position and direction are both regularized between adjacent tracks.
    spatial = .62*identity+.45*d.T@d
    prior = .045*identity+.55*d.T@d+bend*curvature.T@curvature
    system = identity + spatial + prior
    # The first point stays on the given surface.
    solve = np.zeros_like(system)
    solve[1:, 1:] = np.linalg.inv(system[1:, 1:])
    return solve.astype(np.float32), spatial.astype(np.float32), d.astype(np.float32)


def _equidistant(x):
    """Resample a deformed polyline by arclength without extrapolation."""
    lengths = np.linalg.norm(np.diff(x, axis=1), axis=2)
    arc = np.pad(np.cumsum(lengths, axis=1), ((0,0), (1,0)))
    result = x.copy()
    i = np.arange(len(x))
    j = np.zeros(len(x), int)
    for k in range(1, x.shape[1]):
        depth = .5*k
        while True:
            advance = (j < x.shape[1]-2) & (arc[i, j+1] < depth)
            if not advance.any():
                break
            j += advance
        t = ((depth-arc[i, j])/lengths[i, j].clip(1.e-6)).clip(0, 1)
        result[:, k] = x[i, j]+t[:, None]*(x[i, j+1]-x[i, j])
    return result, arc[:, -1]


def joint_tracks(s, volume, raw, points, reference, p=Parameters(), *, guidance=None):
    """Simultaneously align membrane sheets, preserving the original endpoints at depth 0.

    The initial path follows the gated two-sided field. Optional guidance
    contains independent basal and apical direction votes per segment and
    their joint confidence. A weak optical observation has little influence
    on a path constrained from both sides in depth and across its neighbors.
    """
    if raw.shape != (len(s.v), 2*points.shape[1]-1) or points.shape[2] != 3:
        raise ValueError('Trajectory and quadrature dimensions disagree')
    if not p.iterations or not p.max_shift:
        return raw.copy(), points.copy()
    op = _operator(s)
    along = _operator(s, reference)
    gradient, heading, template = _texture_template(s, raw, points, volume, op)
    solve, spatial, d = _step_system(points.shape[1])
    offsets = np.zeros_like(points)
    prior = np.zeros_like(offsets)
    if guidance is not None:
        basal, apical, confidence = guidance
        # Both votes point from the lumen into tissue. Do not bend columns
        # towards disagreement or extrapolate a vote outside tissue.
        strength = confidence*np.clip(dot(basal, apical), 0., 1.)**4
        target = .5*unit(basal+apical)-np.diff(points, axis=1)
        prior = .45*d.T@(strength[..., None]*target)
    def smooth(x):
        return _smooth(s, op, x.reshape(len(x), -1), .78).reshape(x.shape)
    current = raw[:, ::2]
    for _ in range(p.iterations):
        high, scale, support = _texture(s, op, current)
        # Match local texture, with a small additional reward for following
        # the bright part of a ridge. Avoid recruiting cell interiors.
        error = template-high/scale+.10*template.clip(0., 1.)
        w = support*np.clip((scale-.055)/.08, 0., 1.)/np.sqrt(1.+error**2)
        w *= np.isfinite(current) & np.isfinite(raw[:, ::2])
        force = smooth((w*error)[..., None]*gradient)
        mass = smooth(w*dot(gradient, gradient))
        update = force/(mass+.13)[..., None]
        update /= np.maximum(1., np.linalg.norm(update, axis=2, keepdims=True)/.32)
        # The linearized data term, neighboring tracks and the temporal
        # prior are applied to the entire bundle in each iteration.
        neighbor = (along @ offsets.reshape(len(s.v), -1)).reshape(offsets.shape)
        offsets = solve @ (offsets + 1.25*update + prior + spatial @ neighbor)
        offsets -= dot(offsets, heading)[..., None]*heading
        offsets /= np.maximum(1., np.linalg.norm(offsets, axis=2, keepdims=True)/p.max_shift)
        current = _resample(volume, points+offsets)
    adjusted, length = _equidistant(points+offsets)
    # Equal arc lengths also introduce a small longitudinal displacement.
    # Enforce the physical bound after resampling without clipping nodes
    # independently, which would violate their depth coordinates.
    for fraction in (.85, .5, 0.):
        over = np.linalg.norm(adjusted-points, axis=2).max(axis=1) > p.max_shift
        if not over.any():
            break
        if fraction:
            adjusted[over], length[over] = _equidistant(points[over]+fraction*offsets[over])
        else:
            adjusted[over] = points[over]
            length[over] = np.linalg.norm(np.diff(points[over], axis=1), axis=2).sum(axis=1)
    sampled = np.empty_like(raw)
    sampled[:, ::2] = _resample(volume, adjusted)
    sampled[:, 1::2] = _resample(volume, .5*(adjusted[:, 1:]+adjusted[:, :-1]))
    failed = _folded_tracks(s, adjusted)
    sampled[:, 1:][np.repeat(failed[:, 1:], 2, axis=1)] = np.nan
    sampled[np.arange(raw.shape[1])*.25 > length[:, None]+1.e-4] = np.nan
    sampled[~np.isfinite(raw)] = np.nan
    finite = np.isfinite(sampled)
    stop = np.logical_or.accumulate(np.logical_or.accumulate(finite, axis=1) & ~finite, axis=1)
    sampled[stop] = np.nan
    return sampled, adjusted

