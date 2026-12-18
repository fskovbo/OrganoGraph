"""One-to-one epithelial assignment with immutable source and layer identities.

Geometry is in physical microns. Excluded nuclei remain in the measured table.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import joint_fit, membrane_repair as mr
from .nucleus_assignment import PatchRegion


def layer_roles(nuclei,pairs,*,rule='likely'):
    """Collapse disjoint layer pairs only, always in order of basal depth."""
    if rule not in ('likely','best','none'):
        raise ValueError('Unknown layer rule')
    roles = np.full(len(nuclei),'unpaired',object)
    partner = np.full(len(nuclei),-1,int)
    if rule=='none':
        return roles,partner
    depth = nuclei.projection_um.to_numpy()
    keys = nuclei.cell_id.to_numpy()
    for r in pairs.loc[pairs[rule]].itertuples():
        i,j = int(r.outer),int(r.inner)
        if not (0<=i<len(nuclei) and 0<=j<len(nuclei)):
            raise ValueError('Pair outside measured source rows')
        if i==j or partner[i]>=0 or partner[j]>=0:
            raise ValueError('Layer pairs must be disjoint')
        if keys[i]!=r.outer_id or keys[j]!=r.inner_id:
            raise ValueError('Layer pair references another source row')
        if not np.isfinite(depth[[i,j]]).all() or depth[i]==depth[j]:
            raise ValueError('Pair needs two distinct basal depths')
        if depth[i]>depth[j]:
            i,j = j,i
        partner[[i,j]] = j,i
        roles[[i,j]] = 'basal partner','deeper partner'
    return roles,partner


@dataclass(frozen=True)
class Matching:
    max_shift: float = 5.
    value: float = 9.
    deep_value: float = 2.
    move_cost: float = .65
    signal_cost: float = 1.
    switch: float = .65
    two_hops: bool = False
    column_cost: float = 0.

    def __post_init__(self):
        if not (0 < self.max_shift <= 5 and 0 <= self.deep_value <= self.value
                and min(self.move_cost,self.signal_cost,self.switch,self.column_cost)>=0):
            raise ValueError('Invalid motion or fallback settings')


def contacts(net):
    graph = {c:set() for c in net.cells}
    for a,b in net.edges().values():
        graph[a].add(b)
        graph[b].add(a)
    return graph


def clearance(region,points):
    """Distance from points to the piecewise-linear boundary, in XYZ."""
    a = region.boundary
    v = np.roll(a,-1,0)-a
    delta = points[:,None,:]-a
    proj = np.einsum('ijk,jk->ij',delta,v)/np.einsum('ij,ij->i',v,v).clip(1.e-12)
    d = delta-v*proj.clip(0,1)[:,:,None]
    return np.sqrt(np.einsum('ijk,ijk->ij',d,d).min(axis=1))


class Candidates:
    """Locate a pre-scored motion cloud once, then vary matching costs cheaply."""
    def __init__(self,net,table,cloud,roles):
        self.table,self.roles,self.cloud = table,roles,cloud
        self.valid = table.valid.to_numpy() & (roles!='deeper partner')
        self.rows = cloud[:,0].astype(int)
        self.index = joint_fit.validated_index(net)
        self.graph = contacts(net)
        self.ids,hits = self.index.locate(cloud[:,1:4])
        self.anchors = np.full(len(table),-1,int)
        unique,first = np.unique(self.rows,return_index=True)
        self.anchors[unique] = first
        np.testing.assert_array_equal(unique,np.flatnonzero(table.valid))
        np.testing.assert_allclose(table.loc[table.valid,['ref_x','ref_y','ref_z']],cloud[first,1:4],atol=1.e-6)
        self.home = np.where(table.valid,self.ids[self.anchors],-1)
        if np.any(self.valid & (self.home<0)):
            raise ValueError('Ambiguous independent endpoint')
        # A long exchange can use several adjacent cells but each leg must be local.
        self.hop = np.full(len(self.ids),3,int)
        self.center = np.zeros(len(self.ids))
        self.margin = np.zeros(len(self.ids))
        order = np.argsort(self.ids)
        origins = self.home[self.rows]
        for c,region in self.index.regions.items():
            a,b = np.searchsorted(self.ids,[c,c+1],sorter=order)
            use = order[a:b]
            neighbors = self.graph[c]
            second = set().union(*(self.graph[k] for k in neighbors))
            self.hop[use] = np.select([origins[use]==c,np.isin(origins[use],list(neighbors)),
                                       np.isin(origins[use],list(second))],[0,1,2],3)
            self.center[use] = np.linalg.norm(cloud[use,1:4]-region.center,axis=1)/max(region.radius,1.)
            self.margin[use] = clearance(region,cloud[use,1:4])

    def columns(self,outer,inner):
        """Soft physical check of a straight tissue column through each potential patch."""
        from .shell_map import closest,interpolate
        centers = np.zeros((max(self.graph)+1,3))
        keys = np.array(list(self.graph))
        centers[keys] = np.array([self.index.regions[k].center for k in keys])
        i,w,_,dist = closest(outer.xyz,outer.faces,centers[keys])
        if max(dist)>1.e-5:
            raise ValueError('Center off basal sheet')
        d = np.zeros_like(centers)
        d[keys] = inner.lift(interpolate(outer.rays,outer.faces,i,w))-centers[keys]
        x = self.table[['nucleus_x','nucleus_y','nucleus_z']].to_numpy()[self.rows]
        v = d[self.ids]
        r = x-centers[self.ids]
        t = (np.sum(r*v,1)/np.sum(v*v,1).clip(1.e-10)).clip(0,1)
        gap = np.linalg.norm(r-v*t[:,None],axis=1)
        self.column = gap
        return gap

    def solve(self,p=Matching(),*,local=False):
        rows = self.rows
        table = self.table
        is_anchor = np.arange(len(rows))==self.anchors[rows]
        # Never slide around within the same polygon merely to optimize a score.
        ok = (is_anchor | ((self.hop>0)&(self.hop<=1+int(p.two_hops)))) & self.valid[rows]
        ok &= (self.cloud[:,4]<=p.max_shift+1.e-8)&(self.ids>=0)
        if local:
            ok &= is_anchor
        ids = np.flatnonzero(ok)
        signal = self.cloud[:,5]+.75*self.cloud[:,6]
        movement = self.cloud[:,7]
        cost = (p.move_cost*movement + p.signal_cost*signal + p.switch*self.hop
                + 1.15*np.maximum(0.,1.-self.margin/.76)**2 + .40*self.center**2)
        if p.column_cost:
            cost += p.column_cost*np.minimum(10.,np.maximum(0.,self.column-1.6)**1.4)
        depth = table.projection_um.to_numpy()
        # Prefer low cost and then the original row on ties.
        order = np.lexsort((ids,cost[ids],rows[ids],self.ids[ids]))
        ids = ids[order]
        ids = ids[np.r_[True,(np.diff(rows[ids])!=0)|(np.diff(self.ids[ids])!=0)]]
        options = {c:{} for c in self.graph}
        for j in ids:
            options[self.ids[j]][rows[j]] = (cost[j],j)
        score = table.surface_score.fillna(.5).to_numpy()
        miss = p.deep_value+(p.value-p.deep_value)*score
        deep = table.second_layer_flag.to_numpy()
        miss[deep] = p.deep_value
        miss[self.roles=='basal partner'] += 100.
        # Someone already in the cell takes precedence over leaving it vacant.
        # Also keep ordinary projections ahead of very deep ones in a dispute.
        miss[~deep] = np.maximum(miss[~deep],.8*p.value)
        miss += .12*np.clip(10.-depth,-5.,5.)
        resident = set(self.home[self.valid])
        for c in resident:
            for i,(v,j) in options[c].items():
                options[c][i] = (v-30.,j)
        matches,_ = joint_fit.partial_matching(np.flatnonzero(self.valid),options,miss,0.)
        if not resident.issubset(matches):
            raise ValueError('Shuffle created a new vacancy')
        choice = self.anchors.copy()
        owners = np.full(len(table),-1,int)
        for c,i in matches.items():
            owners[i],choice[i] = c,options[c][i][1]
        if np.any((self.roles=='basal partner') & (owners<0)):
            raise ValueError('Basal partner could not be retained')
        out = table.copy()
        out['assigned_patch'] = owners
        out['containing_patch'] = np.where(owners>=0,owners,self.home)
        out['initial_patch'] = self.home
        out.loc[table.valid,list('xyz')] = self.cloud[choice[table.valid],1:4]
        moved = (owners>=0)&(owners!=self.home)
        out['shift_um'] = np.where(moved,self.cloud[choice,4],0.)
        out['hops'] = np.where(moved,self.hop[choice],0)
        out['motion_cost'] = np.where(moved,cost[choice],0.)
        out['crossing_cost'] = np.where(moved,signal[choice],0.)
        if hasattr(self,'column'):
            out['axis_gap_um'] = np.where(owners>=0,self.column[choice],np.nan)
        out['role'] = self.roles
        out['status'] = np.select([self.roles=='deeper partner',~table.valid,moved,
                                   owners>=0,deep],['paired out','unprojected','shuffled',
                                   'resident','deep excess'],default='excess')
        return out



@dataclass(frozen=True)
class ReviewThresholds:
    support: float = .22
    coverage: float = .50
    merge_support: float = .18
    daughter_ratio: float = .32
    nearby: bool = True
    permissive_merge: bool = False

    def __post_init__(self):
        if not (0 <= self.merge_support <= .4 and .1 <= self.support <= .6
                and .25 <= self.coverage <= 1 and .18 <= self.daughter_ratio <= .6):
            raise ValueError('Unsafe review thresholds')


def _routes(candidates,t,cell,allow_neighbor):
    """For each excess point, try entry or a one-cell augmenting exchange."""
    residents = {c:i for i,c in enumerate(t.assigned_patch) if c>=0}
    if cell not in residents:
        return
    i = residents[cell]
    excess = t.status.isin(['excess','deep excess']).to_numpy()
    source = t.initial_patch.to_numpy()
    for j in np.flatnonzero(excess & (source==cell)):
        yield i,j,None
    if not allow_neighbor:
        return
    for other in candidates.graph[cell]:
        for j in np.flatnonzero(excess & (source==other)):
            yield i,j,None
            if other in residents:
                yield i,residents[other],j


def _best_offer(candidates,i,cell):
    ids = np.flatnonzero((candidates.rows==i)&(candidates.ids==cell)&(candidates.cloud[:,4]<=5.+1.e-8))
    if not len(ids):
        return None
    samples = candidates.cloud[ids]
    values = (samples[:,5]+.75*samples[:,6]+.65*samples[:,7]+
              1.15*np.maximum(0.,1.-candidates.margin[ids]/.76)**2)
    k = values.argmin()
    return int(ids[k]),float(values[k])


def divide(net,t,candidates,field,p=ReviewThresholds()):
    """Try local cuts only if they resolve an actual excess after shuffling.

    A neighboring cell can receive an extra nucleus directly or its owner can
    enter the new daughter while an excess point takes that owner's place.
    """
    t = t.copy()
    positions = t[list('xyz')].to_numpy().copy()
    scale = mr._typical(net)
    policy = mr.Policy(spacing=.30,expanded=True,guarded=True)
    records,proposals = [],[]
    wanted = set(t.loc[t.status.isin(['excess','deep excess']),'initial_patch'])
    nearby = set().union(*(candidates.graph[c] for c in wanted)) if p.nearby else set()
    for c in sorted(wanted|nearby):
        area = net.cell_shape(c)['area']
        ratio = area/scale[c]
        if c not in wanted and ratio<1.12 and len(net.cells[c])<7:
            continue
        for i,j,back in _routes(candidates,t,c,p.nearby):
            extra = j if back is None else back
            local = t.at[extra,'initial_patch']==c
            deep = t.at[extra,'second_layer_flag']
            row = dict(cell=c,owner=i,entering=j,extra=extra,local=local,deep=deep,
                       ratio=ratio,accepted=False,reason='no entry')
            records.append(row)
            if deep and (not local or ratio<1.15):
                row['reason'] = 'deep and weak size prior'
                continue
            if local:
                pos,cost = positions[j],0.
            else:
                offer = _best_offer(candidates,j,c)
                if offer is None or offer[1]>10:
                    continue
                pos,cost = candidates.cloud[offer[0],1:4],offer[1]
            distance = np.linalg.norm(pos-positions[i])
            row.update(distance=distance,cost=cost,reason='insufficient spacing')
            if distance < (3.4 if deep or not local else 2.45):
                continue
            votes = np.column_stack(([positions[i],pos],np.ones(2)))
            cuts = mr.Cuts(net,c,field,scale[c],votes,policy)
            row['reason'] = 'no cut'
            for path in cuts.rows:
                if path['separation']<.34:
                    continue
                if row['reason']=='no cut':
                    row.update(path,reason='weak support')
                threshold = (p.support+.055*deep+.06*(not local)+.009*cost
                             -.04*np.clip(ratio-1.25,0.,1.))
                if (path['coverage']<p.coverage or path['strength']<threshold or
                    path['small']<p.daughter_ratio*scale[c] or path['rank']<threshold-.085):
                    continue
                try:
                    trial,change = cuts.apply(net,path)
                    a,b = c,change['cell_b']
                    changed = {k for k in trial.cells if net.cells.get(k)!=trial.cells[k]}
                    mr._check(trial,changed)
                    child = [PatchRegion(trial,k) for k in (a,b)]
                    contains = np.array([r.contains(votes[:,:3]) for r in child])
                    if not (contains.sum(0)==1).all() or not (contains.sum(1)==1).all():
                        continue
                    if min(r.boundary_distance(x)[0] for r,x in
                           zip(child,votes[contains.argmax(1),:3]))<.12:
                        continue
                except ValueError:
                    row['reason'] = 'geometry'
                    continue
                merit = path['rank']-.014*cost-.10*deep-.07*(not local)
                row.update(path,reason='competing proposal',merit=merit)
                proposals.append((merit,row,cuts,path,pos,back,changed-{b}))
                break

    locked,used = set(),set()
    for _,row,cuts,path,pos,back,changed in sorted(proposals,key=lambda x:-x[0]):
        i,j,extra = row['owner'],row['entering'],row['extra']
        c = row['cell']
        source = t.at[extra,'initial_patch']
        if used.intersection((i,j,extra)) or locked.intersection(changed|{source}):
            continue
        trial,change = cuts.apply(net,path)
        child = change['cell_b']
        allocation = PatchRegion(trial,c).contains([positions[i],pos])
        t.loc[[i,j],'assigned_patch'] = np.where(allocation,c,child)
        positions[j] = pos
        if back is not None:
            t.at[back,'assigned_patch'] = source
        if not row['local']:
            offer = _best_offer(candidates,j,c)
            t.at[j,'shift_um'] = candidates.cloud[offer[0],4]
            t.at[j,'hops'] = candidates.hop[offer[0]]
            t.at[j,'motion_cost'] = row['cost']
            t.at[j,'crossing_cost'] = candidates.cloud[offer[0],5:7]@[1.,.75]
        t.at[extra,'status'] = 'recovered by split'
        if back is not None:
            t.at[j,'status'] = 'split exchange'
        row.update(accepted=True,reason='split',child=child)
        used.update((i,j,extra))
        locked.update(changed|{source,child})
        net = trial
    t[list('xyz')] = positions
    return net,t,pd.DataFrame(records)


def consolidate(net,t,field,p=ReviewThresholds()):
    """Merge a vacant fragment only across a weak, well-observed membrane."""
    t = t.copy()
    scale = mr._typical(net)
    vacancy = set(net.cells)-set(t.assigned_patch)
    rows,proposals = [],[]
    for edge,(a,b) in net.edges().items():
        if a not in vacancy and b not in vacancy:
            continue
        c = a if a in vacancy else b
        other = b if c==a else a
        area = net.cell_shape(c)['area']
        ratio = area/scale[c]
        total = (area+net.cell_shape(other)['area'])/(.5*(scale[a]+scale[b]))
        sides = len(net.cells[c])
        w = mr.wall(net,edge,field)
        row = dict(empty=c,neighbor=other,also_empty=other in vacancy,ratio=ratio,combined=total,
                   sides=sides,accepted=False,reason='insufficient evidence',**w)
        rows.append(row)
        fragment = p.permissive_merge and ratio<.7 and sides<=5 and other not in vacancy
        if (w['observed']<.88 or w['length']<1.25 or w['covered']>(.51 if fragment else .44) or
            w['support']>p.merge_support or total>(2. if fragment else 1.82) or
            not (ratio<.58 or (ratio<.89 and sides<=5) or
                 (ratio<.87 and total<1.40 and w['support']<.12))):
            continue
        try:
            proposed,k = mr.join(net,edge)
            mr._check(proposed,{z for z in proposed.cells if proposed.cells[z]!=net.cells[z]})
            if len(proposed.cells[k])>8 or proposed.cell_shape(k)['shape_index']>4.95:
                row['reason'] = 'implausible union'
                continue
        except ValueError:
            row['reason'] = 'geometry'
            continue
        benefit = (.25-w['support']+.12*(6-sides)+.24*(.75-ratio)+.15*(1.4-total)
                   -.08*row['also_empty'])
        row.update(reason='weaker alternative',benefit=benefit)
        if benefit>.07:
            proposals.append((benefit,edge,row))
    locked = set()
    for _,edge,row in sorted(proposals,key=lambda x:-x[0]):
        a,b = row['empty'],row['neighbor']
        if a in locked or b in locked or edge not in net.edges():
            continue
        trial,k = mr.join(net,edge)
        changed = {z for z in net.cells if trial.cells.get(z)!=net.cells[z]}
        if locked.intersection(changed):
            continue
        net = trial
        t.loc[t.assigned_patch==b,'assigned_patch'] = k
        locked.update(changed)
        row.update(accepted=True,reason='merge',retained=k)
    return net,t,pd.DataFrame(rows)


def locate(net,t):
    """Validate assigned positions and report all physical occupants separately."""
    joint_fit.validate_geometry(net)
    index = joint_fit.validated_index(net)
    t = t.copy()
    t['containing_patch'],hits = index.locate(t[list('xyz')].to_numpy())
    assigned = t.assigned_patch>=0
    if (t.assigned_patch[assigned].duplicated().any() or (hits[assigned]!=1).any() or
        not t.containing_patch[assigned].equals(t.assigned_patch[assigned])):
        raise ValueError('Invalid ownership after topology edits')
    return t,index

def interior(region):
    """Choose a central point with clearance, including in concave polygons."""
    samples = region.net.geometry.surface.centres[region.chart.faces]
    accepted = samples[region.contains(samples)]
    xyz = np.vstack((region.center,accepted))
    gap = clearance(region,xyz)
    merit = gap-.32*np.linalg.norm(xyz-region.center,axis=1)
    return xyz[merit.argmax()]


@dataclass(frozen=True)
class VacancyPolicy:
    """Image Z increases toward the poorly imaged pole for these specimens."""
    quantile: float = .75
    cluster: int = 3
    direction: int = 1

    def __post_init__(self):
        if not (.5<=self.quantile<1 and isinstance(self.cluster,int) and self.cluster>=2
                and self.direction in (-1,1)):
            raise ValueError('Check Z quantile, cluster size and Z direction')


def vacancy_zones(graph,z,empty,policy=VacancyPolicy()):
    """Freeze the high-Z connected components before any forced mergers.

    Use a specimen-specific quantile of all basal patch centers. Only
    high-Z vacancies can link two parts of a missing region.
    """
    sign = policy.direction
    heights = np.array(list(z.values()),float)
    if not len(heights) or not np.isfinite(heights).all():
        raise ValueError('Need finite basal Z coordinates')
    limit = sign*np.quantile(sign*heights,policy.quantile)
    high = {i for i in empty if sign*(z[i]-limit)>=0}
    components = {}
    pending = high.copy()
    while pending:
        stack = [pending.pop()]
        group = set(stack)
        while stack:
            adjacent = pending.intersection(graph[stack.pop()])
            pending.difference_update(adjacent)
            group.update(adjacent)
            stack.extend(adjacent)
        for k in group:
            components[k] = (min(group),len(group))
    rows = []
    for c in sorted(empty):
        key,size = components.get(c,(-1,0))
        rows.append((c,z[c],limit,c in high,key,size,size>=policy.cluster))
    return pd.DataFrame(rows,columns=['patch_id','center_z','z_limit','high_z',
                                      'component','cluster_size','eligible']).astype(
                                          {'high_z':bool,'eligible':bool})


def _absorb(net,edge,empty,owner):
    """Delete one separator. Retain the occupied ID and all exterior curves."""
    trial,k = mr.join(net,edge)
    if k!=owner:
        for data in (trial.cells,trial.cell_normals,trial.source_cells,trial.area_targets):
            if k in data:
                data[owner] = data.pop(k)
    if empty in trial.cells or owner not in trial.cells:
        raise ValueError('Invalid ownership after vacancy merge')
    changed = {c for c in trial.cells if net.cells[c]!=trial.cells[c]}
    mr._check(trial,changed)
    return trial


def _separator(profile,ridge):
    """High values favor preserving a boundary. Discount unobserved evidence."""
    evidence = (.50*profile['support']+.17*profile['covered']+
                .13*(1.-profile['gap'])+.20*ridge)
    return profile['observed']*evidence+(1.-profile['observed'])*.6


def narrow_join(length,area_a,area_b,shape,min_evidence):
    """Two substantial lobes touching on a short, well-supported side."""
    return (min_evidence>=.50 and shape>=5. and min(area_a,area_b)>.35*max(area_a,area_b)
            and length<.30*np.sqrt(min(area_a,area_b)))


def resolve_vacancies(net,t,field,alignment,policy=VacancyPolicy(),*,defer_narrow=False):
    """Remove non-cluster vacancies by extending occupied neighbors across weak sides.

    Rank the actual curved sides by local contrast, covered fraction, longest
    continuous break and parallel ridge support. Small geometry penalties
    disfavor very long thin unions or repeatedly growing a single cell.
    """
    index = joint_fit.validated_index(net)
    z = {c:interior(region)[2] for c,region in index.regions.items()}
    active = t[t.assigned_patch>=0].set_index('assigned_patch')
    empty = set(net.cells)-set(active.index)
    zones = vacancy_zones(contacts(net),z,empty,policy)
    if defer_narrow:
        zones['deferred'] = False
    todo = set(zones.loc[~zones.eligible,'patch_id'])
    scale = mr._typical(net)
    decisions = []
    expanded = set()
    while todo:
        progress = False
        for c in sorted(todo,key=lambda k:(net.cell_shape(k)['area']/scale[k],k)):
            options = []
            for edge in mr.cycle_edges(net.cells[c]):
                other, = set(net.edges()[edge])-{c}
                if other not in active.index:
                    continue
                row = dict(empty=c,neighbor=other,u=edge[0],v=edge[1],accepted=False)
                decisions.append(row)
                try:
                    line = net.edge_line(edge)[0]
                    profile = mr.wall(net,edge,field,gaps=True)
                    ridge = alignment(line)
                    row.update(profile,alignment=ridge)
                    evidence = _separator(profile,ridge)
                    row['evidence'] = evidence
                    trial = _absorb(net,edge,c,other)
                    point = active.loc[other,list('xyz')].to_numpy(dtype=float)
                    if not PatchRegion(trial,other).contains(point[None])[0]:
                        raise ValueError('Occupied endpoint would be lost')
                    shape = trial.cell_shape(other)
                    ratio = shape['area']/scale[other]
                    q = shape['shape_index']
                    cost = (evidence+.055*max(0.,q-4.6)+.046*max(0.,ratio-1.6)+
                            .028*max(0,shape['sides']-7)+.09*(other in expanded))
                    row.update(reason='alternative',score=cost,combined=ratio,shape=q,
                               sides=shape['sides'],strong_edge=evidence>=.50)
                    options.append((cost,other,row,trial))
                except ValueError as ex:
                    row['reason'] = str(ex)
            if options:
                _,other,row,trial = min(options,key=lambda item:item[:2])
                todo.remove(c)
                progress = True
                if defer_narrow and narrow_join(row['length'],net.cell_shape(c)['area'],
                        net.cell_shape(other)['area'],row['shape'],min(o[2]['evidence'] for o in options)):
                    zones.loc[zones.patch_id==c,'deferred'] = True
                    row['reason'] = 'narrow supported contact'
                    continue
                net = trial
                row.update(accepted=True,reason='removed')
                expanded.add(other)
        if not progress:
            raise ValueError(f'No valid occupied neighbor for vacancies {sorted(todo)}')
    columns = ['empty','neighbor','u','v','accepted','length','support','covered','observed',
               'gap','alignment','evidence','reason','score','combined','shape','sides','strong_edge']
    return net,zones,pd.DataFrame(decisions,columns=columns)


def complete(net,t,organism,*,eligible):
    """Fill verified vacancies last. Keep every observed record in the audit.

    The artificial record starts with a basal endpoint. Its 3D position is
    estimated separately once the lumen and height have been reconstructed.
    """
    t,index = locate(net,t)
    if t.source_row.duplicated().any() or t.cell_id.duplicated().any():
        raise ValueError('Repeated original ID')
    t['artificial'] = False
    t['active'] = t.assigned_patch.ge(0)
    t['moved'] = t.shift_um.gt(0)
    if (t.shift_um>5.+1.e-7).any() or (t.active & ~t.valid).any():
        raise ValueError('Ineligible assignment')
    if (t.active & t.role.eq('deeper partner')).any() or (~t.active & t.role.eq('basal partner')).any():
        raise ValueError('Pair exclusion order changed')
    centers = {}
    new = []
    filled = set(t.assigned_patch)
    if set(net.cells)-filled!=set(eligible):
        raise ValueError('Unresolved vacancy outside the eligible high-Z clusters')
    for c in sorted(net.cells):
        region = index.regions[c]
        xyz = interior(region)
        centers[c] = xyz
        if c in filled:
            continue
        new.append(dict(organoid=organism,cell_id=f'{organism}_synthetic_{c}',source_row=-1,
                        valid=True,active=True,artificial=True,moved=False,role='synthetic',
                        status='artificial',assigned_patch=c,containing_patch=c,initial_patch=-1,
                        previous_owner=-1,shift_um=0.,hops=0,second_layer_flag=False,
                        confidence=0.,registration='inferred',**dict(zip('xyz',xyz))))
    if new:
        t = pd.concat([t,pd.DataFrame(new)],ignore_index=True)
    t['clearance_um'] = np.nan
    active = t.loc[t.active]
    if (len(active)!=len(net.cells) or set(active.assigned_patch)!=set(net.cells) or
            t.cell_id.duplicated().any()):
        raise ValueError('Incomplete monolayer')
    ids,hits = index.locate(active[list('xyz')].to_numpy())
    if not ((hits==1)&(ids==active.assigned_patch)).all():
        raise ValueError('Final nucleus outside its patch')
    t.loc[t.active,'clearance_um'] = [
        index.regions[c].boundary_distance(x)[0] for c,x in zip(ids,active[list('xyz')].to_numpy())]
    patches = pd.DataFrame([dict(patch_id=c,sides=len(net.cells[c]),center_x=x,center_y=y,center_z=z)
                            for c,(x,y,z) in centers.items()])
    return t,patches
