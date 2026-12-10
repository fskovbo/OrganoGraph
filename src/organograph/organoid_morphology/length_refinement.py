"""Outward opening search bounded by measured crypt depth, not RMS size."""
import numpy as np
from organograph.crypt_morphology.patches import extract_patch, surface_moments
from organograph.crypt_morphology.tilts import opening_frame
from organograph.crypt_morphology.radial import find_radial_origin
from .partition import prepare_crypt_cut, cut_prepared_crypt, partition_from_cuts
from .refinement import opening_candidates
from .villus import choose_origin

# Surface travel and axial depth differ on an oblique/flaring neck. Search a
# larger surface band, then enforce the user's bound on the actual smooth cut.
OUTWARD_STEPS = (.025, .05, .075, .10, .125, .15, .175, .20, .225, .25, .30, .35, .40, .50)


def crypt_length_change(baseline, refined):
    """Opening-centroid to deepest-vertex depth, with an original-axis safeguard.

    This is the same projected physical depth used for s=0 deep, s=1 opening
    in the cell-condition pipeline, not a fitted curved centerline length. Both
    the new opening normal and the frozen original normal must respect the
    length allowance; rotating the opening cannot hide extra axial extent.
    Always compare with the original smoothed crypt, never a previous candidate.
    """
    old, new = opening_frame(baseline), opening_frame(refined)
    length = float(np.max((old.center-baseline.vertices) @ old.normal))
    if length <= 0:
        raise ValueError('Original crypt has no positive projected depth')
    own = float(np.max((new.center-refined.vertices) @ new.normal))
    fixed = float(np.max((new.center-refined.vertices) @ old.normal))
    return dict(baseline_length=length, refined_length=own, original_axis_length=fixed,
                length_relative_change=own/length-1, original_axis_length_relative_change=fixed/length-1,
                guarded_length_increase=max(own, fixed)/length-1)


def iter_length_refinements(vertices, faces, memberships, config, *, max_length_increase=.20,
                           max_trials=600, trials=None, local_trials=None, baseline_patches=None):
    """Yield radial-valid partitions with every changed crypt inside a depth bound.

    Cache individual smoothed cuts. Start with uniform outward shifts and single
    changes, then explore neighbours of the best three radial-clearance states.
    This finite beam search is deterministic, not an anatomical optimum or proof
    that an unresolved organoid cannot be rescued. Caller applies unchanged
    crypt-fit and two-resolution whole-mesh QC before accepting a candidate.
    """
    if not np.isfinite(max_length_increase) or not 0 < max_length_increase <= .20:
        raise ValueError('Require 0 < max_length_increase <= .20')
    if max_trials < 1:
        raise ValueError('Positive search budget required')
    trials = [] if trials is None else trials
    local_trials = [] if local_trials is None else local_trials
    banks = []; configs = []; radii = []
    for i in range(len(memberships)):
        prepared = prepare_crypt_cut(vertices, faces, memberships, i, config)
        original_cut = cut_prepared_crypt(prepared, {})
        original = extract_patch(original_cut[0]['vertices'], original_cut[0]['faces'])
        if baseline_patches is not None:
            expected = baseline_patches[i]
            if expected.vertices.shape != original.vertices.shape or not np.allclose(expected.vertices, original.vertices, atol=1e-8, rtol=0):
                raise ValueError('Original smoothed crypt was not replayed exactly')
        length = crypt_length_change(original, original)['baseline_length']
        radius = prepared[2]
        radii.append(radius)
        extended = dict(config)
        extended['max_displacement_fraction'] = max(config['max_displacement_fraction'], .5*length/radius+.5)
        extended['collar_fraction'] = max(config['collar_fraction'], extended['max_displacement_fraction']+.2)
        larger = prepare_crypt_cut(vertices, faces, memberships, i, extended)
        configs.append(extended)
        options = opening_candidates(prepared[0].original, offsets=(), angles=(5.,10.,15.))
        # Retain all old tilts, and translate tilted cuts outwards as well.
        for fraction in OUTWARD_STEPS:
            options.append(((fraction*length/radius)**2, dict(offset_fraction=fraction*length/radius)))
        tilts = [v for _, v in options if v.get('angle_degrees')]
        for fraction in (.10, .20, .30):
            for tilt in tilts:
                variant = dict(tilt, offset_fraction=fraction*length/radius)
                options.append(((fraction*length/radius)**2+np.tan(np.deg2rad(tilt['angle_degrees']))**2, variant))
        bank = [dict(cost=0., variant={}, cut=original_cut, lengths=crypt_length_change(original, original))]
        for cost, variant in sorted(options, key=lambda x:x[0]):
            if not variant: continue
            row = dict(crypt_index=i, variant=variant, status='rejected', stage='cut')
            try:
                # Pure old tilts use their original support; enlarged/combined
                # shifts use expanded support. Unchanged cuts never change collar.
                use_large = bool(variant.get('offset_fraction'))
                cut = cut_prepared_crypt(larger if use_large else prepared, variant)
                patch = extract_patch(cut[0]['vertices'], cut[0]['faces'])
                lengths = crypt_length_change(original, patch)
                row.update(stage='length', **lengths)
                if lengths['guarded_length_increase'] > max_length_increase+1e-9:
                    raise ValueError('Measured length increase exceeds allowance')
                bank.append(dict(cost=float(cost), variant=variant, cut=cut, lengths=lengths))
                row.update(status='eligible', stage='complete', bank_index=len(bank)-1)
            except (ValueError, RuntimeError) as error:
                row['error'] = str(error)
            local_trials.append(row)
        banks.append(bank)
    n = len(banks); baseline = (0,)*n; seen = set(); frontier = [baseline]
    scores = {}
    def cost(state):
        return sum(banks[i][j]['cost'] for i,j in enumerate(state))
    # Uniform outward travel is useful when several retained necks jointly rule
    # out a radial origin. Include largest eligible pure shifts as well.
    uniform = set()
    for target in OUTWARD_STEPS:
        state = []
        for i, bank in enumerate(banks):
            candidates = [(j, x) for j,x in enumerate(bank) if not x['variant'].get('angle_degrees')]
            j, _ = min(candidates, key=lambda pair:abs(np.sqrt(pair[1]['cost'])-
                target*pair[1]['lengths']['baseline_length']/radii[i]))
            state.append(j)
        uniform.add(tuple(state))
    for iteration in range(n+3):
        proposals = set(frontier)
        for seed in frontier:
            for i in range(n):
                for j in range(len(banks[i])):
                    state = list(seed); state[i] = j; proposals.add(tuple(state))
        if iteration == 0: proposals |= uniform
        # Uniform cuts go first after baseline, then economical single changes.
        ranked = sorted(proposals-seen, key=lambda state:(state != baseline, state not in uniform, cost(state), state))
        for state in ranked:
            if len(seen) >= max_trials: return
            seen.add(state)
            entries = [banks[i][j] for i,j in enumerate(state)]
            variants = [x['variant'] for x in entries]
            row = dict(trial=len(seen), variants=variants, predicted_movement_cost=cost(state),
                       changed_crypts=sum(j != 0 for j in state), status='failed', stage='partition',
                       guarded_length_increase=max(x['lengths']['guarded_length_increase'] for x in entries))
            try:
                parts, source = partition_from_cuts(vertices, faces, [x['cut'] for x in entries])
                row['stage'] = 'origin'; body = parts[0]
                try:
                    origin, info = choose_origin(body['vertices'], body['faces'])
                except (ValueError, RuntimeError) as error:
                    try:
                        _, center, radius = surface_moments(body['vertices'], body['faces'])
                        _, diagnostic = find_radial_origin((body['vertices']-center)/radius, body['faces'])
                        row['radial_margin'] = float(diagnostic['optimized_margin'])
                        scores[state] = row['radial_margin']
                    except (ValueError, RuntimeError): pass
                    raise error
                row.update(status='radial_valid', stage='radial_valid', error='', radial_margin=info['min_clearance_relative'])
                scores[state] = row['radial_margin']
                trials.append(row)
                yield dict(parts=parts, partition=source, variants=variants, origin=origin, origin_info=info,
                           trial=row, lengths=[x['lengths'] for x in entries],
                           cut_configs=[configs[i] if x['variant'].get('offset_fraction') else config for i,x in enumerate(entries)])
            except (ValueError, RuntimeError) as error:
                row['error'] = str(error); trials.append(row)
        available = sorted(scores, key=lambda state:(-scores[state], cost(state), state))
        next_frontier = available[:3]
        if not next_frontier or next_frontier == frontier: return
        frontier = next_frontier
