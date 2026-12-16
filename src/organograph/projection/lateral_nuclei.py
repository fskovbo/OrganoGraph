"""Compare old and field-guided apical projections of the same measured nuclei."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from . import apical_nuclei as paths, lateral


@dataclass(frozen=True)
class Parameters:
    direction_weight: float = .65
    margin: float = .008
    shift_cost: float = .0015
    collision_cost: float = .23

    def __post_init__(self):
        if not (np.isfinite(list(vars(self).values())).all() and min(vars(self).values()) >= 0
                and self.direction_weight <= 1.):
            raise ValueError('Check path scores and direction weight')


def candidates(record, volume, field, dense, p, grid_um):
    """Refine the original moving-window scheme with a shared tissue direction."""
    record = dict(record, sample_xyz=dense['sample_xyz'], sample_faces=dense['sample_faces'])
    par = paths.Parameters(grid_um=grid_um)
    g = field['guide']
    g = g/np.linalg.norm(g, axis=0).clip(1.e-9)
    new = {}
    for mode in ('local', 'apical_only', 'direction'):
        direction = lateral.blend(g, field[mode], p.direction_weight)
        flow = paths.trace(record, volume, direction, par)
        independent, tracked = paths.refine(record, volume, flow, dense['relative'], par)
        new[mode] = tracked
        if mode == 'direction':
            new['independent'] = independent
            new['flow'] = flow
    return new


def measure(route, record, volume, dense):
    """Evaluate every method against identical 3D and unfiltered 2D observations."""
    xyz = route['xyz']
    length = np.nansum(np.linalg.norm(np.diff(route['path'], axis=1), axis=2), axis=1)
    exposure, peak, integral = paths.wall_exposure(volume, route['path']).T
    nearest = cKDTree(xyz).query(xyz, k=2)[0][:, 1]
    roi = record['nucleus_paths']['tracked']
    support = cKDTree(dense['sample_xyz']).query(xyz)[1]
    original = cKDTree(record['sample_xyz']).query(xyz)[1]
    return dict(route, neck=roi['neck'], length_um=length, gap_um=nearest, exposure=exposure,
                peak=peak, integral=integral, distance_um=np.linalg.norm(xyz-record['nuclei_xyz'], axis=1),
                shift_um=np.linalg.norm(xyz-record['projected_xyz'], axis=1),
                change_um=np.linalg.norm(xyz-roi['xyz'], axis=1),
                surface_bcat=paths.surface_value(dense, xyz, dense['relative']),
                previous_bcat=paths.surface_value(dense, xyz, dense['previous_relative']),
                provenance=record['provenance'][original], cycle_um=dense['roundtrip_um'][support],
                basal_fraction=dense['basal_fraction'][support])


def _cost(route):
    # Both terms are from actual TIFF samples. The filtered display is excluded.
    return (.6*route['exposure']+.09*route['peak']+.03*route['integral']
            +.09*np.clip(route['surface_bcat'], 0., 1.))


def choose(previous, options, p):
    """Accept new evidence only when its gain covers uncertainty and displacement.

    Keep both proposals from the two-sided tracker, before and after the
    soft separation step. Resolve competition without hard exclusion or moving
    an endpoint off its own traced trajectory.
    """
    base = _cost(previous)
    proposals = [previous, *options]
    costs = [np.zeros(len(base))]
    for r in options:
        delta = _cost(r)-base+p.margin+p.shift_cost*r['change_um']**2
        cycle = np.nan_to_num(r['cycle_um'], nan=3.)
        delta += .005*np.maximum(0., cycle-1.5)
        ok = ((previous['reason'] == 'hit') & (r['reason'] == 'hit')
              & np.isfinite(delta) & (delta < 0))
        costs.append(np.where(ok, delta, np.inf))
    costs = np.stack(costs, axis=1)
    xyz = np.stack([r['xyz'] for r in proposals], axis=1)
    choice = np.zeros(len(base), int)
    points = xyz[:, 0].copy()
    # Stronger gains move first. This also keeps source table order immaterial
    # to the result except for exact ties.
    order = np.argsort(costs.min(axis=1), kind='stable')
    for _ in range(3):
        changed = False
        for i in order:
            if not np.isfinite(costs[i, 1:]).any():
                continue
            delta = xyz[i, :, None, :]-points
            separation = np.maximum(1.-(delta*delta).sum(axis=2)/1.8**2, 0.)**2
            separation[:, i] = 0.
            j = np.argmin(costs[i]+p.collision_cost*separation.sum(axis=1))
            if choice[i] != j:
                choice[i] = j
                points[i] = xyz[i, j]
                changed = True
        if not changed:
            break
    return choice


def compare(record, volume, dense, new, p):
    previous = record['nucleus_paths']['tracked']
    routes = {k: measure(v, record, volume, dense) for k, v in
              dict(closest=record['nucleus_paths']['closest'], previous=previous, **new).items()}
    options = [routes[k] for k in ('previous', 'direction', 'independent')]
    choice = choose(options[0], options[1:], p)
    fields = ('path', 'steps', 'xyz', 'face', 'reason', 'flow_support', 'ridge_support',
              'tie_changed', 'ambiguous')
    selected = {k: np.stack([r[k] for r in options])[choice, np.arange(len(choice))] for k in fields}
    routes['selected'] = measure(dict(selected, choice=choice), record, volume, dense)
    for r in routes.values():
        review = ((r['gap_um'] < 1.) | (r['provenance'] == 3) | (r['length_um'] > 30.)
                  | (r['shift_um'] > 8.) | (r['cycle_um'] > 2.5) | ~np.isfinite(r['cycle_um'])
                  | ~np.isfinite(r['surface_bcat']) | (r['basal_fraction'] < .10)
                  | (r['change_um'] > 4.) | record['inside_lumen'])
        if 'flow_support' in r:
            review |= (r['flow_support'] < .35) | (r['reason'] != 'hit')
        r['review'] = review | r.get('ambiguous', False) | r.get('tie_changed', False)
    return routes

