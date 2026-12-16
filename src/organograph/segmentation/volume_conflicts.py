"""Compare measured Bcat sheets and paths before any changes to residual conflicts."""
from dataclasses import dataclass
from itertools import combinations
import json

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from ..projection import apical_nuclei as tracker, apical_routes as routes, lateral
from ..projection.membrane_tracking import _basis
from . import cell_layers as layers, joint_crowding as crowd, surface_splits as splits
from . import nucleus_assignment as na, joint_review


@dataclass(frozen=True)
class Review:
    """Optional postprocessing. Neither option changes measured positions or IDs."""
    track_deep: bool = False
    use_volume: bool = False
    min_rise: float = .18
    min_fraction: float = .55
    min_lead: float = .07
    min_coverage: float = .85
    min_ratio: float = 1.15
    max_travel_um: float = 5.

    def __post_init__(self):
        if not (0 < self.min_fraction <= 1 and 0 < self.min_coverage <= 1
                and 0 < self.max_travel_um <= 5 and 0 < self.min_rise < 1
                and 0 < self.min_lead < 1 and 1 <= self.min_ratio <= 3):
            raise ValueError('Invalid membrane, size or travel limits')


def _plane(volume, centers, normals):
    """Compare a disc to both of its parallel flanks, using the same rays."""
    theta = np.arange(8)*np.pi/4
    rings = np.stack((np.cos(theta), np.sin(theta)), axis=1)
    disc = np.vstack((np.zeros((1,2)), .8*rings, 1.6*rings))
    offsets = disc @ _basis(normals)
    points = centers[:,None,None] + offsets[:,:,None] + normals[:,None,None]*np.array(
        [-2.25,-1.75,-.2,0.,.2,1.75,2.25])[None,:,None]
    coords = ((points-volume['origin_xyz'])/volume['spacing_zyx'][::-1])[...,::-1]
    xyz = np.moveaxis(coords,-1,0)
    signal = map_coordinates(volume['image'], xyz, order=1, output=float, cval=np.nan)
    tissue = map_coordinates(volume['labels'], xyz, order=0, cval=0) == volume['label_id']
    valid = (tissue & np.isfinite(signal)).all(axis=-1)
    cap = np.maximum(signal[:,:,:2].mean(2),signal[:,:,-2:].mean(2))
    peak = signal[:,:,2:5].mean(2)
    rise = (peak-cap)/np.maximum(cap,450.)
    median = np.ma.median(np.ma.array(rise, mask=~valid), axis=1).filled(0.)
    fraction = (valid & (rise >= .15)).mean(1)
    return median, fraction, valid.mean(1)


def sheet_test(volume, first, second, depth_axis, p):
    """Search two competing orientations. Plane normals are in physical XYZ.

    The stack hypothesis has a membrane perpendicular to the tissue axis.
    A lateral wall follows that axis. Both allow the same tilts and offsets.
    """
    delta = second-first
    axis = lateral.unit(depth_axis)
    axis[np.linalg.norm(axis,axis=1)<.5] = [0.,0.,1.]
    vec = lateral.unit(delta)
    axis = np.where((lateral.dot(vec,axis)<0)[:,None], -axis, axis)
    side = lateral.unit(vec-lateral.dot(vec,axis)[:,None]*axis)
    parallel = np.linalg.norm(side,axis=1)<.1
    side[parallel] = _basis(axis[parallel])[:,0]
    result = {}
    angles = np.deg2rad(np.array([-24.,-12.,0.,12.,24.]))
    w = np.linspace(.28,.72,9)
    centers = first[:,None]+w[:,None]*delta[:,None]
    for key, a, b in [('stack',axis,side),('lateral',side,axis)]:
        normals = a[:,None]*np.cos(angles)[:,None]+b[:,None]*np.sin(angles)[:,None]
        normals, locations = np.broadcast_arrays(normals[:,:,None],centers[:,None])
        rise, fraction, coverage = _plane(volume, locations.reshape(-1,3), normals.reshape(-1,3))
        shape = normals.shape[:3]
        rise, fraction, coverage = (x.reshape(shape) for x in (rise,fraction,coverage))
        # A proposed plane has to separate the two measured nuclear centers.
        margin = abs(lateral.dot(normals,delta[:,None,None]))*np.minimum(w,1.-w)
        good = (coverage>=p.min_coverage)&(margin>=1.65)
        score = np.where(good, np.maximum(0.,rise).clip(max=1.)*fraction, 0.)
        j = score.reshape(len(vec),-1).argmax(1)
        tilt, pos = np.unravel_index(j,shape[1:])
        take = np.arange(len(vec)),tilt,pos
        for label, x in [('rise',rise),('fraction',fraction),('coverage',coverage),('score',score)]:
            result[key+'_'+label] = x[take]
        result[key+'_position'] = w[pos]
        result[key+'_angle'] = np.rad2deg(angles[tilt])
    alignment = abs(lateral.dot(vec,axis))
    result['alignment'] = alignment
    label = np.full(len(vec),'indeterminate',dtype='U16')
    for key, other, condition in [('lateral','stack',alignment<.78), ('stack','lateral',alignment>.78)]:
        ok = (condition & (result[key+'_score']-result[other+'_score']>=p.min_lead)
              & (result[key+'_fraction']>=p.min_fraction) & (result[key+'_rise']>=p.min_rise)
              & (np.linalg.norm(depth_axis,axis=1)>.25))
        label[ok] = key
    result['sheet'] = label
    return pd.DataFrame(result)


def restore(rec, evidence, quality):
    """Restore the final basal cycles with the exact on-mesh piecewise edges."""
    geom = na.SurfaceGeometry(na.SurfaceGraph(rec['mesh']))
    net = na.PolygonNetwork(geom,evidence,quality,na.PolygonParameters())
    net.cells = {int(k):tuple(v) for k,v in json.loads((rec['folder']/'cycles.json').read_text()).items()}
    net.xyz = dict(zip(rec['corner_ids'],rec['corners']))
    for k, point in net.xyz.items():
        net.anchors[k] = point
        net.coordinates[k] = np.zeros(2)
        net.node_limits[k] = net.p.max_corner_shift_um
    net.source_cells = {k:(k,) for k in net.cells}
    for c, cycle in net.cells.items():
        net.cell_normals[c] = geom.normal(np.mean([net.xyz[j] for j in cycle],axis=0))
    for e in rec['edges'].itertuples():
        edge = (e.corner_a,e.corner_b)
        start, stop = np.searchsorted(rec['segment_edge'], [e.edge_id,e.edge_id+1])
        net.saved_curves[edge] = (rec['segments'][start:stop],rec['segment_faces'][start:stop])
        if e.inferred:
            net.new_edges.add(edge)
    net.set_area_targets()
    return net


def trace_deep(volume, direction, grid, net, index, t, apical):
    """Follow the bidirectional field in reverse toward the first basal intersection.

    A failed track remains unprojected. Save the closest point as a diagnostic only.
    """
    import igl
    ids = np.flatnonzero(~t.valid)
    if not len(ids):
        return pd.DataFrame(columns=['row','cell_id','reason','accepted']), {}
    raw = apical['nuclei_xyz'][ids]
    v, f = net.geometry.surface.v, net.geometry.surface.f.astype(np.int64)
    dist2, face, foot = igl.point_mesh_squared_distance(raw,v,f)
    rec = dict(vertices=v, faces=f, nuclei_xyz=raw, face=face, projected_xyz=foot,
               inside_lumen=apical['inside_lumen'][ids], distance_um=np.sqrt(dist2))
    result = tracker.trace(rec, volume, -direction, tracker.Parameters(grid_um=grid.grid_um))
    owner, hits = index.locate(result['xyz'])
    exposure, peak, _ = tracker.wall_exposure(volume,result['path']).T
    log, paths = [], {}
    before = t.valid.to_numpy().copy()
    existing = t[list('xyz')].to_numpy()[before]
    tree = cKDTree(existing)
    for k,i in enumerate(ids):
        xy = result['xyz'][k]
        route = result['path'][k,:result['steps'][k]+1]
        reason = result['reason'][k]
        if reason == 'hit':
            if hits[k] != 1:
                reason = 'ambiguous polygon'
            elif not routes.valid_routes(rec,volume,route[None])[0]:
                reason = 'invalid tissue path'
        success = reason == 'hit'
        ratio, margin = np.nan,np.nan
        if success:
            peer = tree.query(xy,k=min(6,len(existing)))[1]
            median = np.median(t.projection_um.to_numpy()[before][peer])
            gap = np.linalg.norm(xy-raw[k])
            ratio = gap/max(median,.5)
            margin = index.regions[owner[k]].boundary_distance(xy)[0]
            paths[i] = route
            t.loc[i,list('xyz')] = xy
            t.loc[i,['projection_um','valid','depth_ratio','second_layer_flag','containing_patch']] = [
                gap,True,ratio,ratio>=1.75,owner[k]]
        log.append(dict(row=i,cell_id=t.cell_id[i],reason=reason,accepted=success,
                        nearest_um=np.sqrt(dist2[k]),steps=result['steps'][k],
                        exposure=exposure[k],peak=peak[k],flow=result['flow_support'][k],
                        depth_ratio=ratio,margin_um=margin,patch=owner[k] if success else -1))
    return pd.DataFrame(log), paths


def extend_pairs(t, apical, pairs, volume, deep):
    """Retain selected links and consider new partners involving a deferred track only."""
    if deep.empty:
        return pairs.copy()
    new_rows = deep.loc[deep.accepted,'row']
    candidates = layers.layer_pairs(t,apical,volume)
    hits = candidates.outer.isin(new_rows) | candidates.inner.isin(new_rows)
    used = pairs.loc[pairs.best,['inner','outer']].to_numpy().ravel()
    available = ~candidates.outer.isin(used)&~candidates.inner.isin(used)
    extra = layers.classify(candidates[hits & available].reset_index(drop=True))
    for k in ('inner','outer'):
        extra[k+'_id'] = t.cell_id.to_numpy()[extra[k].to_numpy(int)]
    return pd.concat([pairs, extra],ignore_index=True)



def sheet_review(t, raw, volume, direction, grid, p):
    """Score each crowded pair and all selected partners, including cross-patch pairs."""
    keys = {}
    for c, group in t[t.valid].groupby('containing_patch'):
        for i,j in combinations(group.index,2):
            keys[i,j] = c
    lookup = dict(zip(t.cell_id,t.index))
    for i in t.index[t.pair_role.eq('basal-facing')]:
        keys.setdefault(tuple(sorted([i,lookup[t.partner_id[i]]])), -1)
    if not keys:
        return pd.DataFrame(columns=['patch','first','second','sheet','advice'])
    i,j = np.array(list(keys)).T
    # Determine depth orientation independently of either fitted polygon.
    mid = .5*(raw[i]+raw[j])
    local = lateral.sample(direction,mid,volume,grid)
    tab = sheet_test(volume,raw[i],raw[j],local,p)
    tab[['axis_x','axis_y','axis_z']] = lateral.unit(local)
    tab['patch'] = list(keys.values())
    tab['first'],tab['second'] = i,j
    tab['first_id'],tab['second_id'] = t.cell_id.to_numpy()[i],t.cell_id.to_numpy()[j]
    tab['linked'] = t.partner_id.to_numpy()[i]==t.cell_id.to_numpy()[j]
    tab['advice'] = np.select(
        [tab.linked & tab.sheet.eq('lateral'),tab.linked & tab.sheet.eq('stack'),
         tab.sheet.eq('stack'),tab.sheet.eq('lateral')],
        ['Review conflicting pair','Stack supported','Review potential stack','Check divider or alternate route'],
        default='Insufficient evidence')
    return tab


def _splits(net, t, sheets, p):
    """Propose a straight basal chord only for two distinct, unpaired projections."""
    owner = t.containing_patch.to_numpy().copy()
    assigned = t.assigned_patch.to_numpy().copy()
    flag = t.second_layer_flag.to_numpy()
    depth = t.projection_um.to_numpy()
    xyz = t[list('xyz')].to_numpy()
    sizes = crowd._typical_areas(net, owner, flag)
    params = crowd.CrowdingParameters(min_child_ratio=.34,max_child_q=4.55)
    log = []
    for row in sheets[sheets.sheet.eq('lateral') & (sheets.patch>=0)].itertuples():
        c = row.patch
        ids = np.array([row.first,row.second])
        ratio = net.cell_shape(c)['area']/sizes[c]
        aspect = crowd._aspect(net,c)
        note = dict(parent=c,child=-1,accepted=False,added_row=-1,edge_a=-1,edge_b=-1,
                    supported=False,area_ratio=ratio,aspect=aspect,reason='Protected, paired or ambiguous')
        log.append(note)
        if ((owner==c).sum()!=2 or (assigned[ids]>=0).sum()!=1
                or t.loc[ids,'protected'].any() or t.loc[ids,'partner_id'].notna().any()
                or t.loc[ids,'deferred'].any()):
            continue
        if ratio < p.min_ratio and not (ratio>=1. and aspect>=1.65):
            note['reason'] = 'Insufficient basal room'
            continue
        region = na.PatchRegion(net,c)
        note['reason'] = 'No plausible aligned chord'
        for rank, (args,stats) in enumerate(crowd._candidates(
                net,c,region,xyz[ids],flag[ids],depth[ids],sizes[c],params)):
            if rank==60:
                break
            if (stats['spacing_um'] < 3. or stats['separation']<.45
                    or (not stats['supported'] and (ratio<1.38 or flag[ids].any()))):
                continue
            # Map the fractional membrane position between the two nuclei to
            # their surface endpoints. Reject dividers far from this estimate.
            a,b = (args[2]-region.chart.origin)@region.chart.basis
            d = b-a
            predicted = xyz[ids[0]] + row.lateral_position*(xyz[ids[1]]-xyz[ids[0]])
            uv = (predicted-region.chart.origin)@region.chart.basis-a
            error = np.linalg.norm(uv-d*np.clip(uv@d/(d@d),0.,1.))
            if error>1.25:
                continue
            try:
                trial, child, mask, _, wall = splits.divide(net,c,args,xyz,owner,sizes[c],params)
            except ValueError as exc:
                note['reason'] = str(exc)
                continue
            net = trial
            extra = ids[assigned[ids]<0][0]
            owner[mask] = child
            assigned[ids] = owner[ids]
            note.update(child=child,accepted=True,added_row=extra,edge_a=wall[0],edge_b=wall[1],
                        supported=stats['supported'],reason='Lateral Bcat sheet',error_um=error)
            break
    t['assigned_patch'] = assigned
    t['containing_patch'] = owner
    return net, pd.DataFrame(log,columns=['parent','child','accepted','added_row','edge_a','edge_b',
                                          'supported','area_ratio','aspect','reason','error_um'])


def _alternative(raw, endpoints, mesh, volume, outward, grid):
    """Compare trajectories using identical fixed ends and regularization for each option."""
    dist = np.linalg.norm(endpoints-raw,axis=1).max()
    frac = np.linspace(0.,1.,max(9,int(np.ceil(dist/.45))+1))
    init = raw[None,None]+frac[:,None]*(endpoints[:,None]-raw)
    curves = routes._relax(volume,init,outward,grid)
    valid = routes.valid_routes(mesh,volume,curves)
    exposure, peak, _ = tracker.wall_exposure(volume,curves).T
    return curves, valid, exposure, peak


def transfers(net, index, t, used_um, raw, volume, direction, grid, sheets, p):
    """Consider only true neighboring vacancies. No displacement of a resident."""
    xyz = t[list('xyz')].to_numpy().copy()
    assigned = t.assigned_patch.to_numpy().copy()
    owner = t.containing_patch.to_numpy().copy()
    log, proposals, routes_by_row = [], {}, {}
    empty = net.cells.keys()-set(owner)
    stack = sheets[sheets.sheet.eq('stack')]
    excluded = set(stack['first']) | set(stack['second'])
    surface = net.geometry.surface
    mesh = dict(vertices=surface.v,faces=surface.f.astype(np.int64))
    outward = -direction
    for edge, cells in net.edges().items():
        a,b = cells
        if a in empty:
            a,b = b,a
        if b not in empty or a not in assigned or (owner==a).sum()<2:
            continue
        for i in np.flatnonzero((owner==a)&(assigned<0)):
            entry = dict(row=i,source=a,target=b,flagged=bool(t.second_layer_flag[i]),
                         reason='Partner or stack evidence',cost=np.nan)
            log.append(entry)
            if i in excluded or pd.notna(t.partner_id[i]) or t.deferred[i] or t.protected[i]:
                continue
            limit = p.max_travel_um-used_um[i]
            # Report the volume comparison even if travel would veto the move.
            entry['reason'] = 'No valid surface path'
            move, clearance = joint_review._entry(index,net.edge_line(edge)[0],xyz,i,a,b,
                                                   max(limit,0.),net.evidence)
            if move is None:
                continue
            curves, valid, exposure, peak = _alternative(
                raw[i],np.array([xyz[i],move.path[-1]]),mesh,volume,outward,grid)
            entry.update(length_um=move.length,clearance=clearance,current=exposure[0],
                         proposed=exposure[1],current_peak=peak[0],proposed_peak=peak[1])
            if move.length>limit:
                entry['reason'] = 'Beyond remaining travel budget'
            elif not valid.all() or not np.isfinite(exposure).all() or clearance<.45:
                entry['reason'] = 'Insufficient coverage or clearance'
            elif exposure[1]+.025>=exposure[0] or peak[1]>.95 or peak[1]>peak[0]:
                entry['reason'] = 'No clear reduction in wall crossings'
            else:
                proposals[len(log)-1] = (move,curves)
                entry.update(reason='eligible',cost=move.length**2+exposure[1])
    table = pd.DataFrame(log,columns=['row','source','target','flagged','reason','cost','length_um',
                                      'clearance','current','proposed','current_peak','proposed_peak'])
    chosen = joint_review._select(table)
    table.loc[table.reason=='eligible','reason'] = 'Competing claim'
    for k in chosen:
        move,curves = proposals[k]
        i = move.row
        table.at[k,'reason'] = 'Selected'
        t.loc[i,['assigned_patch','containing_patch']] = move.target
        t.loc[i,list('xyz')] = move.path[-1]
        t.loc[i,'moved_um'] += move.length
        routes_by_row[f'surface_{i}'] = move.path
        routes_by_row[f'alternatives_{i}'] = curves
    return table, routes_by_row



def evaluate(record, volume, direction, grid, evidence, quality, p):
    """Review deferred nuclei last. Only accepted paths contribute to containment."""
    base, apical = record['basal'], record['apical_before']
    raw = apical['nuclei_xyz']
    t = base['nuclei'].copy()
    t['deferred'] = ~t.valid
    t['volume_flag'] = ''
    pairs = record['apical']['pairs'].copy()
    net = restore(base,evidence,quality)
    index = na.PatchIndex(net)
    np.testing.assert_array_equal(index.locate(t[list('xyz')].to_numpy())[0], t.containing_patch)
    deep = pd.DataFrame(columns=['row','cell_id','reason','accepted'])
    paths = {}
    if p.track_deep:
        deep, paths = trace_deep(volume,direction,grid,net,index,t,apical)
        pairs = extend_pairs(t,apical,pairs,volume,deep)
        flags = layers.flag_rows(t,pairs)
        t[flags.columns] = flags.replace('',np.nan)
        t.loc[t.deferred & ~t.valid,'layer_evidence'] = 'no basal projection'
    sheets = (sheet_review(t,raw,volume,direction,grid,p) if p.use_volume else
              pd.DataFrame(columns=['patch','first','second','sheet','advice']))
    moves = pd.DataFrame(columns=['row','reason'])
    decisions = pd.DataFrame(columns=['parent','accepted','reason'])
    if p.use_volume:
        for label in ('lateral','stack'):
            rows = sheets[sheets.sheet.eq(label)][['first','second']].to_numpy(int).ravel()
            t.loc[rows,'volume_flag'] = label
        net, decisions = _splits(net,t,sheets,p)
        if decisions.accepted.any():
            index = na.PatchIndex(net)
        travel = record['basal_before']['nuclei'].surface_move_um.fillna(0.) + t.moved_um
        moves, saved = transfers(net,index,t,travel,raw,volume,direction,grid,sheets,p)
        paths.update(saved)
        _claim(t,decisions.loc[decisions.accepted.eq(True),'added_row'],'3D lateral divider')
        _claim(t,moves.loc[moves.reason.eq('Selected'),'row'],'3D vacancy transfer')
    # A deferred projection must never take another nucleus's place or vote
    # for a divider. It can only claim a remaining truly unoccupied interior.
    for q in deep[deep.accepted.eq(True)].itertuples():
        i = q.row
        if (t.partner_id.isna()[i] and t.volume_flag[i]!='stack' and
                (t.containing_patch==q.patch).sum()==1 and q.patch not in t.assigned_patch.values
                and q.margin_um>=.75 and q.flow>=.25 and q.peak<.95 and q.exposure<.08
                and record['apical']['nuclei'].supported_single[i]):
            t.loc[i,'assigned_patch'] = q.patch
            _claim(t,[i],'Deferred sole occupant')
    final = t.assigned_patch.to_numpy()
    containing,hits = index.locate(t[list('xyz')].to_numpy())
    np.testing.assert_array_equal(containing,t.containing_patch)
    np.testing.assert_array_equal(hits,t.valid.astype(int))
    np.testing.assert_array_equal(containing[final>=0],final[final>=0])
    if index.errors or len(set(final[final>=0]))!=(final>=0).sum():
        raise ValueError('Invalid geometry or duplicate assignment')
    if decisions.accepted.any():
        if splits.poly.crossing_edges(net) or any(len(c)!=2 for c in net.edges().values()):
            raise ValueError('Topology changed outside the proposed split')
        data = splits.curves(net,base,1.,decisions)
    else:
        data = {k:base[k] for k in ('corner_ids','corners','segments','segment_faces','segment_edge','edges')}
        data['cycles'] = net.cells
    patches = pd.DataFrame([dict(patch_id=c,sides=len(cycle),tangent_area_um2=net.cell_shape(c)['area'],
                         occupancy=int((containing==c).sum()),vacant=c not in final)
                         for c,cycle in sorted(net.cells.items())])
    return dict(data,nuclei=t,patches=patches,pairs=pairs,deep=deep,sheets=sheets,
                volume_splits=decisions,volume_moves=moves),paths


def _claim(t,rows,method):
    t.loc[list(rows),'method'] = method
    t.loc[list(rows),'recovered'] = True

