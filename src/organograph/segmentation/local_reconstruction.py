"""Counterfactual basal fits on a fixed one-ring perimeter, in XYZ microns."""
from dataclasses import dataclass, replace
from itertools import combinations
import numpy as np
import pandas as pd

from . import bcat_polygons as poly, joint_topology as topo, joint_crowding as crowd
from . import nucleus_assignment as na, cell_layers, volume_conflicts as volume


@dataclass(frozen=True)
class Parameters:
    min_area_ratio: float = 1.08
    min_child_ratio: float = .34
    min_margin_um: float = .45
    max_fragment_ratio: float = .68
    min_gain: float = 1.
    trials: int = 3

    def __post_init__(self):
        if not (1 <= self.min_area_ratio <= 3 and 0 < self.min_child_ratio < .5
                and 0 < self.max_fragment_ratio < 1 and 0 < self.min_margin_um <= 2
                and 0 <= self.min_gain < 100 and isinstance(self.trials, int) and self.trials > 0):
            raise ValueError('Invalid local review settings')


def restore(record):
    with np.load(record['info']['partition']) as z:
        net = volume.restore(record['basal'], z['evidence'], z['quality'])
        # Preserve thin peaks that disappear when smoothing the watershed field.
        net.basal_excess = z['normalized_excess']
        if 'refined_file' in z:
            from .refined_evidence import RefinedEvidence
            net.basal_excess = RefinedEvidence.load(net.geometry.surface.f,str(z['refined_file']),clip=False)
            net.evidence = RefinedEvidence.load(net.geometry.surface.f,str(z['refined_file']))
    net.p = replace(net.p, geometry_weight=.9, side_penalty=1.6, area_penalty=1.,
                    angle_penalty=.4, min_area_um2=10., max_area_um2=500.)
    return net


def ring(net, c):
    return {d for e in topo.cycle_edges(net.cells[c]) for d in net.edges()[e]}


def _local_edges(net, cells):
    return {e for c in cells & net.cells.keys() for e in topo.cycle_edges(net.cells[c])}


def _interior(net, cells):
    edges = _local_edges(net, cells)
    fixed = {k for e in edges if not cells.issuperset(net.edges()[e]) for k in e}
    return {k for edge in edges for k in edge} - fixed


def _fit(trial, cells, point, owner, free=(), steps=(.55,.3), fixed=()):
    corners = _interior(trial,cells)-set(fixed)
    seeds = {}
    for c in cells & trial.cells.keys():
        ids = np.flatnonzero(owner==c)
        if c in free:
            ids = np.flatnonzero(na.PatchRegion(trial,c).contains(point))
        seeds[c] = point[ids]

    def clearance(net,c):
        # Fast during coordinate descent. Exact curved containment is checked later.
        if not len(seeds[c]):
            return 0.
        v = np.array([net.xyz[k] for k in net.cells[c]])
        d = np.roll(v,-1,axis=0)-v
        x = seeds[c][:,None]-v
        t = np.clip((x*d).sum(2)/np.maximum((d*d).sum(1),1.e-9),0.,1.)
        distance = np.linalg.norm(x-t[:,:,None]*d,axis=2).min(1)
        return 6.*np.sum(np.maximum(.75-distance,0.)**2)
    for k in corners:
        if k not in trial.node_charts:
            trial.node_charts[k] = trial.geometry.chart(trial.xyz[k],4.)
    if steps:
        trial.optimize(corners=corners, steps=steps,cell_cost=clearance)
    topo._feasible(trial,cells)
    for c in cells & trial.cells.keys():
        if not 4 <= len(trial.cells[c]) <= 9:
            raise ValueError('Irregular neighborhood')
    return trial


def _score(net, cells):
    """Fixed surroundings cancel. Penalize drift, unsupported length and shape."""
    edges = _local_edges(net,cells)
    return (.48*sum(net.edge_stats(e)['cost'] for e in edges if cells.issuperset(net.edges()[e]))
            + sum(net.cell_shape(c)['cost'] for c in cells & net.cells.keys())
            + sum(net.anchor_cost(k) for k in _interior(net,cells)))


def _members(net, cells, point, owner, free):
    """Preserve every membership outside the explicitly rebuilt polygon(s)."""
    mask = np.zeros(len(point), int)
    changed = {}
    for c in sorted(cells & net.cells.keys()):
        region = na.PatchRegion(net,c)
        hit = region.contains(point)
        if c in free:
            changed[c] = (region, np.flatnonzero(hit))
        elif not np.array_equal(hit,owner==c):
            raise ValueError('Would cross a neighbor nucleus')
        mask += hit
    if not np.array_equal(mask, np.isin(owner,list(cells)).astype(int)):
        raise ValueError('Ambiguous containment')
    if poly.crossing_edges(net,_local_edges(net,cells)):
        raise ValueError('Crossing')
    return changed


def _reference(net, cells, point, owner):
    original = _score(net, cells)
    try:
        candidate = _fit(net.clone(), cells,point,owner)
        _members(candidate,cells,point,owner,set())
        return min(original, _score(candidate,cells))
    except ValueError:
        return original


def _variants(net, cell, cells):
    """Test the original junctions and a short-edge exchange within the same rim."""
    yield net, 'original'
    inside = _interior(net,cells)
    edges = [e for e in topo.cycle_edges(net.cells[cell]) if inside.issuperset(e)]
    for e in sorted(edges,key=lambda k:net.edge_stats(k)['length']):
        stats = net.edge_stats(e)
        if stats['length'] > 3.2 or stats['support'] > .65:
            continue
        try:
            trial, _ = topo.t1(net,e)
            changed, _ = poly._affected(net,trial)
            if changed <= cells:
                yield trial, 'exchange'
                break
        except ValueError:
            continue


def _ridge_profile(chart, field, ends):
    """Measure sustained prominence over the brighter flank, excluding junctions."""
    delta = ends[:,1]-ends[:,0]
    normal = np.column_stack((-delta[:,1],delta[:,0]))
    normal /= np.maximum(np.linalg.norm(delta,axis=1)[:,None],1.e-8)
    centers = ends[:,0,None]+np.linspace(.15,.85,19)[:,None]*delta[:,None]
    offsets = np.array([0.,-.8,.8,-1.25,1.25])
    xy = centers[:,:,None]+offsets[:,None]*normal[:,None,None]
    values = chart.sample(xy.reshape(-1,2),field).reshape(len(ends),19,5)
    flanks = (values[:,:,1:3]+values[:,:,3:5])/2
    excess = values[:,:,0]-flanks.max(axis=2)
    # A single bright crossing or endpoint must not outweigh a dim continuous line.
    prominence = np.nan_to_num(excess.clip(-.05,.2),nan=-.05).mean(axis=1)
    return prominence, (excess>.02).mean(axis=1)


def _ridge_cut(net, c, xyz, region, margin):
    """Search all orientations before compactness pruning, including long dividers."""
    chart = region.chart
    sites = []
    for edge in topo.cycle_edges(net.cells[c]):
        samples = na._edge_sites(net,edge,np.linspace(.06,.94,25))
        stubs = samples[:,None]-np.array([net.xyz[k] for k in edge])
        sites.append(samples[np.linalg.norm(stubs,axis=2).min(axis=1)>=net.p.min_edge_length_um])
    pairs,points = [],[]
    for i,j in combinations(range(len(sites)),2):
        if min(j-i,len(sites)-j+i)<2 or not (len(sites[i]) and len(sites[j])):
            continue
        x,y = np.meshgrid(np.arange(len(sites[i])),np.arange(len(sites[j])),indexing='ij')
        points.append(np.stack([sites[i][x.ravel()],sites[j][y.ravel()]],axis=1))
        pairs.extend([(i,j)]*x.size)
    if not points:
        return None,0.,0.
    points = np.concatenate(points)
    ends = (points-chart.origin)@chart.basis
    d = ends[:,1]-ends[:,0]
    normal = np.column_stack((-d[:,1],d[:,0]))/np.maximum(np.linalg.norm(d,axis=1)[:,None],1.e-8)
    distance = np.einsum('ijk,ik->ij',(xyz-chart.origin)@chart.basis-ends[:,0,None],normal)
    ids = np.flatnonzero((distance.min(1)<=-margin)&(distance.max(1)>=margin))
    line = ends[ids,0,None]+np.linspace(.07,.93,13)[:,None]*d[ids,None]
    ids = ids[region.path.contains_points(line.reshape(-1,2)).reshape(len(ids),13).all(1)]
    if not len(ids):
        return None,0.,0.
    score,coverage = _ridge_profile(chart,getattr(net,'basal_excess',net.evidence),ends[ids])
    j = np.argmax(score)
    k = ids[j]
    return (*pairs[k],points[k]),float(score[j]),float(coverage[j])


def _cuts(net, c, xyz, flags, depth, target, p):
    params = crowd.CrowdingParameters(min_child_ratio=p.min_child_ratio*.85,
                max_child_q=4.95, min_margin_um=p.min_margin_um)
    found = set()
    for args, stats in crowd._candidates(net,c,na.PatchRegion(net,c),xyz,flags,depth,target,params):
        if args[:2] in found:
            continue
        found.add(args[:2])
        yield args, stats
        if len(found) >= p.trials:
            break


class Review:
    """Hold measurements fixed. Changes affect copies of fitted data only."""
    def __init__(self, record, params=Parameters()):
        self.p = params
        self.net = restore(record)
        b, a = record['basal'], record['apical']
        self.t = b['nuclei'].copy()
        self.pairs = a['pairs'].copy()
        self.pairs['reopened'] = False
        self.xyz = self.t[list('xyz')].to_numpy().copy()
        self.owner = self.t.containing_patch.to_numpy().copy()
        self.assigned = self.t.assigned_patch.to_numpy().copy()
        self.travel = (record['basal_before']['nuclei'].surface_move_um.fillna(0.)
                       + self.t.moved_um).to_numpy()
        self.raw = a['nuclei_xyz']
        self.apical = self.t.apical_patch.to_numpy()
        self.visible = (a['nuclei'].reason.eq('hit') & (a['nuclei'].margin_um>=.3)
                        & self.t.apical_patch.map(a['patches'].set_index('patch_id').boundary_support).ge(.6)
                        & self.t.apical_count.eq(1)).to_numpy()
        self.links = {tuple(sorted((e.cell_a,e.cell_b))) for e in a['edges'].itertuples()
                      if e.valid and not e.weak}
        self.sheets = {tuple(sorted((r.first,r.second))):r for r in b['sheets'].itertuples()}
        self.depth = self.t.projection_um.to_numpy()
        self.flags = self.t.second_layer_flag.to_numpy()
        self.deferred = self.t.deferred.to_numpy()
        self.protected = self.t.protected.to_numpy()
        self.partners = {}
        for q in self.pairs[self.pairs.best].itertuples():
            self.partners[q.inner] = q.outer
            self.partners[q.outer] = q.inner
        self.targets = crowd._typical_areas(self.net,self.owner,self.flags)
        self.edits = []
        self.vacancies = []

    def _separate(self,i,j):
        return (self.visible[i] and self.visible[j] and self.apical[i]!=self.apical[j]
                and self.t.apical_before[i]!=self.t.apical_before[j])

    def _evidence(self,ids):
        """Freeze prior links. Reopen only on joint apical and 3D contradiction."""
        votes = {}
        for i,j in combinations(sorted(ids),2):
            s = self.sheets.get((i,j))
            lateral = s is not None and s.sheet=='lateral'
            distinct = self._separate(i,j)
            paired = self.partners.get(i)==j
            if ((s is not None and s.sheet=='stack') or
                    (paired and not (distinct and lateral and s.lateral_score>=.35))):
                votes[i,j] = -1.
            elif lateral or distinct:
                votes[i,j] = (2.5*distinct + (2.+2.*s.lateral_score if lateral else 0.))
        return votes

    def split(self,c):
        net, p = self.net, self.p
        ids = np.flatnonzero(self.owner==c)
        incumbent = ids[self.assigned[ids]==c]
        target = self.targets.get(c, net.area_targets[c])
        ratio = net.cell_shape(c)['area']/target
        votes = self._evidence(ids)
        row = dict(parent=c, count=len(ids), area_ratio=ratio, accepted=False,
                   reason='Insufficient independent evidence', child=-1, alternatives=0,
                   gain=np.nan, method='', new_owner='', reopened=False, corners_moved=0,
                   peak_prominence=np.nan,peak_coverage=np.nan,wall_coverage=np.nan)
        if len(incumbent)!=1 or len(ids)<2 or self.protected[ids].any():
            row['reason'] = 'Protected or missing incumbent'
            return row
        if ratio < p.min_area_ratio and not (ratio>=.95 and crowd._aspect(net,c)>=1.7):
            row['reason'] = 'Insufficient basal area'
            return row
        if max(votes.values(),default=0)<=0 and (ratio<1.6 or min(votes.values(),default=0)<0):
            return row
        region = na.PatchRegion(net,c)
        cut,peak,coverage = _ridge_cut(net,c,self.xyz[ids],region,p.min_margin_um)
        row.update(peak_prominence=peak,peak_coverage=coverage)
        shape = net.cell_shape(c)
        aspect = crowd._aspect(net,c)
        compact = (5<=shape['sides']<=7 and aspect<=1.55 and shape['shape_index']<=3.95
                   and np.mean([net.edge_stats(e)['support'] for e in topo.cycle_edges(net.cells[c])])>=.8)
        if compact and (peak<.025 or coverage<.4):
            row['reason'] = 'Intact outline without an interior basal ridge'
            return row
        strong = peak>=.08 and coverage>=.65
        # A long wall can leave two genuinely narrow cells. Scale the geometry
        # prior on both sides of the comparison using the unedited parent.
        stretch = 1.
        original_params = net.p
        if strong and aspect>=1.8 and max(votes.values(),default=0.)>=2.:
            stretch = min(aspect,2.5)
            net = net.clone()
            net.p = replace(net.p,geometry_weight=net.p.geometry_weight/stretch**2)
        cells = ring(net,c)
        before = _reference(net,cells,self.xyz,self.owner)
        best = None
        row['reason'] = 'No feasible divider'
        for variant, kind in _variants(net,c,cells):
            try:
                proposals = list(_cuts(variant,c,self.xyz[ids],self.flags[ids],self.depth[ids],target,p))
                if cut is not None and peak>=.025 and coverage>=.4 and variant is net:
                    proposals.append((cut,{}))
                if len(ids)>2:
                    for pair, vote in votes.items():
                        if vote>0:
                            ix = list(pair)
                            proposals.extend(_cuts(variant,c,self.xyz[ix],self.flags[ix],
                                                   self.depth[ix],target,p))
            except ValueError:
                continue
            for args, _ in proposals:
                row['alternatives'] += 1
                try:
                    initial, info = poly.split_proposal(variant,c,*args)
                    child,wall = info['cell_b'],info['new_edge']
                    group = cells|{child}
                except ValueError:
                    continue
                # Keep the fixed-junction fit as a candidate. Moving junctions
                # to a bright ridge can degrade a child or cross a nearby point.
                for steps in ((.55,.3),()):
                    try:
                        # Anchor an exceptional long cut on its measured ridge,
                        # while still allowing neighboring junctions to relax.
                        fixed = wall if stretch>1 and args is cut else ()
                        trial = _fit(initial.clone(),group,self.xyz,self.owner,{c,child},steps,fixed)
                        children = _members(trial,group,self.xyz,self.owner,{c,child})
                        # Recheck the fitted line. Relaxation can rotate a divider
                        # away from the membrane that justified proposing it.
                        endpoints = np.array([trial.xyz[k] for k in wall])
                        chart = region.chart
                        uv = (endpoints-chart.origin)@chart.basis
                        score,fraction = _ridge_profile(chart,getattr(net,'basal_excess',net.evidence),uv[None])
                        if compact and (score[0]<.025 or fraction[0]<.4):
                            continue
                        if strong and (score[0]<.65*peak or fraction[0]<.55):
                            continue
                        bonus = self._evaluate_cut(trial, children, target, votes, wall,stretch)
                        if bonus is None:
                            continue
                        reward, extra, reopen = bonus
                        if strong:
                            reward += 5.*fraction[0]
                        gain = before-_score(trial,group)+reward-1.-.6*(kind=='exchange')
                        if not np.isfinite(gain) or (best and gain<=best[0]):
                            continue
                        method = 'Basal ridge' if args is cut else kind
                        best = gain,trial,child,children,extra,reopen,method,float(fraction[0])
                    except ValueError:
                        continue
        if best is None:
            return row
        gain,trial,child,children,extra,reopen,kind,support = best
        trial.p = original_params
        row.update(gain=gain,method=kind,reason='Insufficient gain',wall_coverage=support)
        if gain < p.min_gain:
            return row
        # The original owner and its polygon retain their IDs.
        if incumbent[0] in children[child][1]:
            trial.cells[c],trial.cells[child] = trial.cells[child],trial.cells[c]
            children[c],children[child] = children[child],children[c]
        self.owner[children[child][1]] = child
        self.assigned[extra] = child
        self.t.loc[extra,['method','recovered']] = ['Local divider',True]
        for i,j in reopen:
            mask = self.pairs.best & self.pairs.outer.isin([i,j]) & self.pairs.inner.isin([i,j])
            self.pairs.loc[mask,['best','likely','reopened']] = [False,False,True]
            del self.partners[i], self.partners[j]
        self.net = trial
        moved = sum(np.linalg.norm(trial.xyz[k]-net.xyz[k])>.01 for k in _interior(net,cells))
        row.update(accepted=True,reason='Accepted',child=child,new_owner=self.t.cell_id[extra],
                   reopened=bool(reopen),corners_moved=moved)
        return row

    def _evaluate_cut(self,trial,children,target,votes,wall,stretch=1.):
        margin = {}
        side = {}
        for c,(region,ids) in children.items():
            shape = trial.cell_shape(c)
            if (not len(ids) or not 4<=shape['sides']<=8 or shape['shape_index']>4.5+.9*(stretch-1)
                    or shape['area']<max(10.,self.p.min_child_ratio*target)
                    or crowd._aspect(trial,c)>2.35*stretch):
                return
            for i in ids:
                margin[i] = region.boundary_distance(self.xyz[i])[0]
                side[i] = c
        crossed = {key:v for key,v in votes.items() if side[key[0]]!=side[key[1]]}
        if min(crossed.values(),default=0)<0:
            return
        reopen = [(i,j) for i,j in crossed if self.partners.get(i)==j]
        occupied = {side[i] for i in side if self.assigned[i]>=0}
        free = [i for i in side if side[i] not in occupied and not self.deferred[i]
                and (i not in self.partners or (i,self.partners[i]) in reopen
                     or (self.partners[i],i) in reopen)]
        if not free:
            return
        extra = min(free,key=lambda i:(self.flags[i],self.depth[i],-margin[i]))
        if margin[extra]<self.p.min_margin_um:
            return
        support = trial.edge_stats(wall)
        strength = max((v for pair,v in crossed.items() if extra in pair),default=0.)
        # A group can supply distinct evidence from separate neighbors.
        # Count each modality only once even if two partners both see a wall.
        if strength>0:
            wall_votes = [self.sheets[pair].lateral_score for pair in crossed if extra in pair
                          and pair in self.sheets and self.sheets[pair].sheet=='lateral']
            if wall_votes and any(self._separate(*pair) for pair in crossed if extra in pair):
                strength = 4.5+2.*max(wall_votes)
        region = next(iter(children.values()))[0]
        ok, ridge = na._ridge(region, np.array([trial.xyz[k] for k in wall]),trial,na.AssignmentParameters())
        # A weak basal wall needs independent 3D and apical evidence or strong shape.
        area = sum(trial.cell_shape(c)['area'] for c in children)/target
        if not ok and (strength<4.5 and (strength<2. or area<1.4)):
            return
        if (strength<2. or self.flags[extra]) and not ok and strength<4.5:
            return
        if strength<2. and (support['support']<.55 or area<1.55):
            return
        if any(self.flags[i] for i in side) and strength<2.:
            return
        reward = strength + min(1.,margin[extra]) + 3.*ridge['ridge_contrast'] + 2.*ok
        return reward, extra, reopen


    def _witnesses(self,c,i):
        neighbors = np.flatnonzero(np.isin(self.assigned,list(ring(self.net,c)-{c})))
        return sum(tuple(sorted((self.apical[i],self.apical[j]))) in self.links
                   for j in neighbors if self.visible[j])

    def _transfer(self,c,region):
        """One short, independently supported correction into a true vacancy."""
        import igl
        net = self.net
        options = []
        for other in sorted(ring(net,c)-{c}):
            ids = np.flatnonzero(self.owner==other)
            if len(ids)<2 or other not in self.assigned:
                continue
            for i in ids:
                if (self.assigned[i]>=0 or i in self.partners or self.deferred[i]
                        or self.protected[i] or self.t.volume_flag[i]=='stack'):
                    continue
                path = region.entry(self.xyz[i],na.AssignmentParameters(entry_inset_um=.65))
                if path is None or path[0]+self.travel[i]>5. or region.boundary_distance(path[1])[0]<.35:
                    continue
                votes = self._witnesses(c,i)-self._witnesses(other,i)
                surf = net.geometry.surface
                _,_,foot = igl.point_mesh_squared_distance(self.raw[[i]],surf.v,surf.f.astype(np.int64))
                direct = region.contains(foot)[0] and region.boundary_distance(foot[0])[0]>.4
                if (not direct and (not self.visible[i] or votes<2)) or votes<0:
                    continue
                if self.flags[i] and not (direct and votes>=1):
                    continue
                options.append((int(direct)+votes-.3*path[0],i,path))
        if not options:
            return
        options.sort(reverse=True,key=lambda v:v[0])
        if len(options)>1 and options[0][0]-options[1][0]<.5:
            return
        _,i,(distance,end) = options[0]
        self.xyz[i] = end
        self.assigned[i] = self.owner[i] = c
        self.t.loc[i,['method','recovered']] = ['Local vacancy transfer',True]
        self.t.loc[i,'moved_um'] += distance
        self.travel[i] += distance
        return i

    def _recut(self,c,log):
        """Replace an unsupported divider between a vacancy and a double.

        Keep the two polygon IDs. Require a stronger basal ridge and an
        improved one-ring fit even without credit for filling the vacancy.
        """
        net = self.net
        best = None
        for edge in topo.cycle_edges(net.cells[c]):
            other, = set(net.edges()[edge])-{c}
            ids = np.flatnonzero(self.owner==other)
            if len(ids)!=2 or self.protected[ids].any() or self.deferred[ids].any():
                continue
            if any(i in self.partners for i in ids) or other not in self.assigned:
                continue
            votes = self._evidence(ids)
            old = net.edge_stats(edge)
            if old['support']>.55 or max(votes.values(),default=0)<=0:
                continue
            cells = ring(net,c)|ring(net,other)
            target = np.median([net.area_targets[k] for k in cells])
            before = _reference(net,cells,self.xyz,self.owner)
            try:
                merged = absorb(net,edge,other)
                if not poly._affected(net,merged)[0]<=cells:
                    continue
                cuts = list(_cuts(merged,other,self.xyz[ids],self.flags[ids],self.depth[ids],target,self.p))
            except ValueError:
                continue
            for args,_ in cuts:
                log['alternatives'] += 1
                try:
                    trial,info = poly.split_proposal(merged,other,*args)
                    new,wall = info['cell_b'],info['new_edge']
                    if new!=c:
                        for attr in ('cells','cell_normals','source_cells','area_targets'):
                            values = getattr(trial,attr)
                            values[c] = values.pop(new)
                    _fit(trial,cells,self.xyz,self.owner,{c,other})
                    children = _members(trial,cells,self.xyz,self.owner,{c,other})
                    result = self._evaluate_cut(trial,children,target,votes,wall)
                    if result is None or trial.edge_stats(wall)['support']<max(.6,old['support']+.15):
                        continue
                    gain = before-_score(trial,cells)
                    if np.isfinite(gain) and gain>=self.p.min_gain and (not best or gain>best[0]):
                        i = result[1]
                        if i in children[other][1]:
                            trial.cells[c],trial.cells[other] = trial.cells[other],trial.cells[c]
                        best = gain,trial,other,i
                except ValueError:
                    continue
        if best:
            gain,self.net,other,i = best
            self.owner[i] = self.assigned[i] = c
            self.t.loc[i,['method','recovered']] = ['Local replacement divider',True]
            log.update(method='Replace divider',reason='Stronger wall and two interiors',
                       neighbor=other,gain=gain,accepted=True,new_owner=self.t.cell_id[i])
        return bool(best)

    def vacancy(self,c):
        net,p = self.net,self.p
        shape = net.cell_shape(c)
        target = net.area_targets[c]
        ratio = shape['area']/target
        links = topo.cycle_edges(net.cells[c])
        measured = [(net.edge_stats(e),e) for e in links]
        support = np.average([s['support'] for s,e in measured],
                             weights=[s['length'] for s,e in measured])
        log = dict(parent=c,area_ratio=ratio,sides=len(links),support=support,
                   weakest=min(s['support'] for s,e in measured),accepted=False,neighbor=-1,
                   method='Review local fit',reason='Ambiguous outline',alternatives=0,
                   gain=np.nan,new_owner='')
        if c in self.owner:
            log.update(method='Review layer',reason='Already contains a projected nucleus')
            return log
        region = na.PatchRegion(net,c)
        row = self._transfer(c,region)
        if row is not None:
            log.update(method='Transfer',reason='Independent positional support',
                       accepted=True,new_owner=self.t.cell_id[row])
            return log
        if self._recut(c,log):
            return log
        if support>=.68 and ratio>=.65 and shape['shape_index']<=4.4:
            log.update(method='Preserve outline',reason='Possible missing nucleus')
        if ratio>p.max_fragment_ratio:
            return log
        cells = ring(net,c)
        before = None
        best = None
        for stats,e in measured:
            if stats['support']>.42 or stats['observed']<.85 or stats['quality']<.15:
                continue
            other = next(x for x in net.edges()[e] if x!=c)
            ids = np.flatnonzero(self.owner==other)
            if len(ids)!=1 or self.assigned[ids[0]]!=other or ids[0] in self.partners:
                continue
            _, ev = na._ridge(region,np.array([net.xyz[k] for k in e]),net,na.AssignmentParameters())
            if ev['ridge_contrast']>.015 or ev['ridge_fraction']>.45 or ev['ridge_observed']<.8:
                continue
            candidate_area = ratio+net.cell_shape(other)['area']/target
            if not .65<=candidate_area<=1.55:
                continue
            log['alternatives'] += 1
            if before is None:
                before = _reference(net,cells,self.xyz,self.owner)
            try:
                trial = absorb(net,e,other)
                changed,_ = poly._affected(net,trial)
                if not changed <= cells:
                    continue
                _fit(trial,cells,self.xyz,self.owner)
                combined = trial.cell_shape(other)
                if (not 5<=combined['sides']<=8 or combined['shape_index']>4.28
                        or not .63<=combined['area']/target<=1.55 or crowd._aspect(trial,other)>1.9):
                    continue
                _members(trial,cells,self.xyz,self.owner,set())
                gain = before-_score(trial,cells)-1.5*stats['support']
                if np.isfinite(gain) and (best is None or gain>best[0]):
                    best = gain,trial,other
            except ValueError:
                continue
        if best:
            gain,trial,other = best
            log.update(gain=gain,neighbor=other,reason='Possible fragment, insufficient gain')
            if gain>=p.min_gain:
                log.update(accepted=True,method='Absorb fragment',reason='Weak internal edge and improved fit')
                self.net = trial
        return log

    def crowded(self):
        for c in sorted(self.targets,key=lambda k:(-self.net.cell_shape(k)['area']/self.targets[k], k)):
            self.edits.append(self.split(c))

    def empty(self):
        vacant = self.net.cells.keys()-set(self.assigned)
        for c in sorted(vacant,key=lambda k:(self.net.cell_shape(k)['area']/self.net.area_targets[k],k)):
            self.vacancies.append(self.vacancy(c))

    def result(self):
        """Audit the final surface globally before it can enter any cache."""
        net = self.net
        index = na.PatchIndex(net)
        actual,hits = index.locate(self.xyz)
        np.testing.assert_array_equal(actual,self.owner)
        np.testing.assert_array_equal(hits,self.t.valid.astype(int))
        matched = self.assigned>=0
        np.testing.assert_array_equal(self.assigned[matched],actual[matched])
        kept = self.t.assigned_patch>=0
        np.testing.assert_array_equal(self.assigned[kept],self.t.assigned_patch[kept])
        if index.errors or len(set(self.assigned[matched]))!=matched.sum():
            raise ValueError('Inconsistent polygons or duplicate owners')
        topo._feasible(net,set(net.cells))
        data = poly.describe_network(net)
        if not data['edges'].valid.all():
            raise ValueError('Invalid or intersecting shared edges')
        e = data['edges']
        e['weak'] = (e.support<.4)|(e.observed_fraction<.8)
        patches = data.pop('cells').rename(columns={'cell_id':'patch_id'})
        patches['occupancy'] = [int((actual==k).sum()) for k in patches.patch_id]
        patches['vacant'] = ~patches.patch_id.isin(self.assigned)
        t = self.t.copy()
        t['assigned_patch'] = self.assigned.copy()
        t['containing_patch'] = self.owner.copy()
        t[list('xyz')] = self.xyz.copy()
        flags = cell_layers.flag_rows(t,self.pairs)
        t[flags.columns] = flags.replace('',np.nan)
        t['reopened'] = t.cell_id.isin(self.pairs.loc[self.pairs.reopened,['outer_id','inner_id']].values.ravel())
        edits = pd.DataFrame(self.edits) if self.edits else pd.DataFrame(columns=['parent','accepted'])
        vacancies = pd.DataFrame(self.vacancies) if self.vacancies else pd.DataFrame(columns=['parent','accepted'])
        return dict(data,patches=patches,nuclei=t,pairs=self.pairs.copy(),edits=edits,vacancies=vacancies)


def absorb(net,edge,keep):
    """Suppress a spurious edge and its degree-two ends while preserving the owner ID."""
    if keep not in net.edges()[edge]:
        raise ValueError('Owner is not incident')
    trial,info = poly.merge_proposal(net,edge)
    a = info['cell_a']
    if a!=keep:
        trial.cells[keep] = trial.cells.pop(a)
        trial.source_cells[keep] = trial.source_cells.pop(a)
        trial.cell_normals.pop(a)
        trial.cell_normals[keep] = net.cell_normals[keep]
        trial.area_targets.pop(a,None)
        trial.area_targets[keep] = net.area_targets[keep]
    return trial

