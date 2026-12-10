"""Bounded geometric opening refinement on an unchanged parent membrane."""
import json
import numpy as np
from organograph.crypt_morphology.patches import extract_patch, surface_moments
from organograph.crypt_morphology.tilts import opening_frame
from organograph.crypt_morphology.radial import find_radial_origin
from .partition import partition_membrane
from .villus import choose_origin


def opening_candidates(patch, *, offsets=(.025, .05, .10, .15, .20, .25),
                       angles=(5., 10., 15.), directions=tuple(range(0, 360, 45))):
    """Outward shifts and physical tilts, ordered by predicted RMS rim movement.

    Cost is dimensionless, using the original patch RMS size and arclength
    weights. It is a search ordering, not the measured final contour movement.
    The unchanged candidate is always first. No detector tip or axis is used.
    """
    radius = surface_moments(patch.vertices, patch.faces)[2]
    rim = patch.vertices[patch.boundary]
    weights = np.linalg.norm(np.roll(rim, -1, axis=0)-rim, axis=1)
    weights = (weights+np.roll(weights, 1))/2; weights /= weights.sum()
    frame = opening_frame(patch)
    choices = [(0., {})]
    for offset in offsets:
        if not np.isfinite(offset) or offset <= 0: raise ValueError('Offsets must be positive')
        choices.append((float(offset**2), dict(offset_fraction=float(offset))))
    for angle in angles:
        if not np.isfinite(angle) or not 0 < angle < 45: raise ValueError('Require 0 < tilt < 45 degrees')
        for direction in directions:
            axis = np.cos(np.deg2rad(direction))*frame.u+np.sin(np.deg2rad(direction))*frame.v
            shift = np.tan(np.deg2rad(angle))*((rim-frame.center)@axis)/radius
            choices.append((float(weights@shift**2), dict(angle_degrees=float(angle), direction_degrees=float(direction))))
    return sorted(choices, key=lambda x:(x[0], json.dumps(x[1], sort_keys=True)))


def iter_boundary_refinements(vertices, faces, memberships, config, *, trials=None,
                             max_trials=180, offsets=(.025, .05, .10, .15, .20, .25),
                             angles=(5., 10., 15.)):
    """Yield exact, radially valid partitions in a bounded local search.

    Try baseline, single-opening changes and uniform outward shifts in increasing
    predicted squared rim movement. If none can be accepted by the caller, take
    the best failed radial-clearance state and add another opening change. This
    is a deterministic greedy search, not a globally optimal anatomical boundary.
    The caller may reject a yielded partition after refitting/assembly and resume.
    All clipping, smoothing, neighbouring-crypt and topology checks remain active.
    """
    if max_trials < 1: raise ValueError('Positive search budget required')
    trials = [] if trials is None else trials
    banks = [opening_candidates(extract_patch(vertices, faces, ids), offsets=offsets, angles=angles)
             for ids in memberships]
    if any(x > config['max_displacement_fraction'] for x in offsets):
        raise ValueError('Outward shifts exceed the existing displacement limit')
    n = len(banks); baseline = (0,)*n; seed = baseline; seen = set()
    best_score = -np.inf
    for depth in range(n+1):
        proposals = {seed}
        for i in range(n):
            if seed[i]: continue
            for option in range(1, len(banks[i])):
                state = list(seed); state[i] = option; proposals.add(tuple(state))
        if depth == 0:
            for offset in offsets:
                proposals.add(tuple(next(j for j, (_, v) in enumerate(bank) if v.get('offset_fraction') == offset) for bank in banks))
        ranked = sorted(proposals-seen, key=lambda state:(sum(banks[i][j][0] for i,j in enumerate(state)), state))
        next_seed = None; next_score = best_score
        for state in ranked:
            if len(seen) >= max_trials: return
            seen.add(state)
            variants = [banks[i][j][1] for i,j in enumerate(state)]
            row = dict(trial=len(seen), variants=variants,
                       predicted_movement_cost=sum(banks[i][j][0] for i,j in enumerate(state)),
                       changed_crypts=sum(j != 0 for j in state), status='failed', stage='partition')
            try:
                parts, source = partition_membrane(vertices, faces, memberships, config, variants=variants)
                row['stage'] = 'origin'; body = parts[0]
                try:
                    origin, info = choose_origin(body['vertices'], body['faces'])
                except (ValueError, RuntimeError) as error:
                    # A failed hull margin ranks partial improvements only. The
                    # accepted origin still follows choose_origin's common rule.
                    try:
                        _, center, radius = surface_moments(body['vertices'], body['faces'])
                        _, diagnostic = find_radial_origin((body['vertices']-center)/radius, body['faces'])
                        score = diagnostic['optimized_margin']
                        row['radial_margin'] = score
                        if score > next_score+1e-10 and any(j == 0 for j in state):
                            next_seed, next_score = state, score
                    except (ValueError, RuntimeError): pass
                    raise error
                row.update(status='radial_valid', stage='radial_valid', error='',
                           radial_margin=info['min_clearance_relative'])
                trials.append(row)
                yield dict(parts=parts, partition=source, variants=variants, origin=origin,
                           origin_info=info, trial=row)
            except (ValueError, RuntimeError) as error:
                row['error'] = str(error); trials.append(row)
        if next_seed is None: return
        seed, best_score = next_seed, next_score
