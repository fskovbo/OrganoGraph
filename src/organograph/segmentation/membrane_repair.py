"""Review a curved basal cell network in physical tangent charts.

All candidate cuts are sampled on the observed Bcat image. Optional, immutable
nucleus projections only modulate the evidence needed to accept a cut.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from . import bcat_polygons as poly, joint_fit
from .joint_topology import cycle_edges
from .nucleus_assignment import PatchRegion, _edge_sites, _subdivide_curve

try:
    from numba import njit, prange
except ImportError:
    prange = range
    def njit(**kwargs):
        return lambda f:f


@dataclass(frozen=True)
class Policy:
    spacing: float = .46
    grid: float = .18
    gain: float = .12
    split: float = .445
    merge: float = .19
    prior: float = 1.
    expanded: bool = False
    guarded: bool = False
    late: bool = False

    def __post_init__(self):
        if not (0 < self.grid <= .35 and .25 <= self.spacing <= .8 and
                0 <= self.merge < self.split <= 1 and 0 <= self.prior <= 1 and 0 < self.gain <= 1):
            raise ValueError('Invalid membrane search parameters')


@njit(cache=True)
def _read(im, x, y):
    i,j = int(x),int(y)
    if x<0 or y<0 or i+1>=im.shape[0] or j+1>=im.shape[1]:
        return np.nan
    x,y = x-i,y-j
    return ((1.-x)*((1.-y)*im[i,j]+y*im[i,j+1])+
            x*((1.-y)*im[i+1,j]+y*im[i+1,j+1]))


@njit(cache=True)
def _response(a,b,c):
    # A bright junction at either end should not make a dark chord attractive.
    rise = a-.5*(b+c)
    contrast = a-max(b,c)
    evidence = .34*min(a,1.05)+.52*min(.75,max(-.35,rise))+.18*min(.6,max(-.25,contrast))
    hit = a>.14 and rise>.055 and contrast>-.09
    return min(.85,evidence), 1. if hit else 0.


@njit(cache=True,parallel=True)
def _scan(image, low, pixel, uv, pairs, nuclei, confidence, flank):
    """For each chord try a fan of modest arcs. Score the interior and both halves."""
    out = np.zeros((len(pairs),7))
    for k in prange(len(pairs)):
        i,j = pairs[k]
        x,y = uv[i]
        u,v = uv[j,0]-x,uv[j,1]-y
        length = np.sqrt(u*u+v*v)
        ux,uy = u/length,v/length
        best = -1.e3
        for sign in (0,-1,1,-2,2,-3,3):
            bend = .34*sign
            slope = 4*bend/length
            if abs(slope)>1.05:
                continue
            left,right,hits,valid = 0.,0.,0.,0
            for m in range(18):
                t = .10+.8*(m+.5)/18
                q = 4*t*(1-t)*bend
                a = (x+t*u-q*uy-low[0])/pixel
                b = (y+t*v+q*ux-low[1])/pixel
                d = slope*(1-2*t)
                width = min(flank,.67+length*.055)/pixel/np.sqrt(1+d*d)
                dx,dy = (uy+d*ux)*width, (ux-d*uy)*width
                c,l,r = _read(image,a,b),_read(image,a-dx,b+dy),_read(image,a+dx,b-dy)
                if np.isfinite(c+l+r):
                    s,h = _response(c,l,r)
                    valid += 1
                    hits += h
                    if m<9:
                        left += s
                    else:
                        right += s
            if valid<14:
                continue
            response = (left+right-.22*abs(left-right))/18.
            coverage = hits/18.
            # A projected point close to either side of the candidate is ambiguous.
            # Use only the strongest independent vote on each side.
            pos,neg = 0.,0.
            for h in range(len(nuclei)):
                p,q = nuclei[h,0]-x,nuclei[h,1]-y
                t = min(1.,max(0.,(p*ux+q*uy)/length))
                dist = q*ux-p*uy-4*t*(1-t)*bend
                vote = confidence[h]*min(1.,max(0.,(abs(dist)-.15)/1.20))
                if dist>0:
                    pos = max(pos,vote)
                else:
                    neg = max(neg,vote)
            separation = min(pos,neg)
            strength = response+.125*coverage
            merit = strength-.042*slope*slope-.018*bend*bend+.09*separation
            if merit>best:
                best = merit
                out[k,0],out[k,1],out[k,2] = merit,strength,bend
                out[k,3],out[k,4],out[k,5],out[k,6] = coverage,separation,response,valid
    return out


def _ring(net, cell, chart, spacing):
    points,owners,eligible = [],[],[]
    ring = net.cells[cell]
    for i,edge in enumerate(cycle_edges(ring)):
        curve,_ = net.edge_line(edge)
        length = np.linalg.norm(curve[:,1]-curve[:,0],axis=1).sum()
        count = max(2,int(np.ceil(length/spacing)))
        t = np.arange(count)/count
        points.extend(_edge_sites(net,edge,t if ring[i]==edge[0] else 1.-t))
        owners.extend([i]*count)
        eligible.extend(np.minimum(t,1.-t)*length>=.66)
    xyz = np.array(points)
    uv = (xyz-chart.origin)@chart.basis
    return xyz,uv,np.asarray(owners),np.flatnonzero(eligible)


def _cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def _raster(chart, field, uv, step):
    low = uv.min(0)-2.
    size = np.ceil((uv.max(0)+2.-low)/step).astype(int)
    points = low+step*np.indices(size).reshape(2,-1).T
    z = chart.sample(points,field).reshape(tuple(size)).clip(0,1.55)
    im = gaussian_filter(np.nan_to_num(z),.135/step)
    im[~np.isfinite(z)] = np.nan
    return low,im


class Cuts:
    """Rank membrane paths between samples of a curved, possibly merged perimeter."""
    def __init__(self, net, cell, field, typical, votes, p, *, pair=False, region=None):
        self.cell = cell
        self.region = region = region or PatchRegion(net,cell)
        ring = net.cells[cell]
        xyz,uv,owners,idx = _ring(net,cell,region.chart,p.spacing)
        self.xyz,self.owners,self.uv = xyz,owners,uv
        i,j = (idx[k] for k in np.triu_indices(len(idx),1))
        sides = owners[j]-owners[i]
        du = uv[j]-uv[i]
        length = np.linalg.norm(du,axis=1)
        integral = np.r_[0.,_cross(uv,np.roll(uv,-1,axis=0)).cumsum()]*.5
        area = integral[-1]
        child = integral[j]-integral[i]+.5*_cross(uv[j],uv[i])
        minimum = max(8.,min(15.,(.16 if p.expanded else .22)*typical))
        gap = 1 if p.expanded and not pair and len(votes)>1 else 2
        valid = ((sides>=gap)&(sides<=len(ring)-gap)&(length>2.20)&
                 (np.minimum(child,area-child)>.70*minimum))
        i,j,length,child,sides,du = (x[valid] for x in (i,j,length,child,sides,du))
        self.rows = []
        if not len(i):
            return
        low,im = _raster(region.chart,field,uv,p.grid)
        xy = (votes[:,:3]-region.origin)@region.chart.basis
        aspect = np.linalg.cond(uv-uv.mean(0)) if p.expanded and pair else 1.
        long = aspect>1.95
        compressed = p.guarded and aspect>2.75
        values = _scan(im,low,p.grid,uv,np.column_stack([i,j]),xy,votes[:,3]*p.prior,
                       .75 if long else 1.18)
        merit,strength,bend,coverage,separation,response,observed = values.T
        child += 2./3.*length*bend
        small = np.minimum(child,area-child)
        # Reject cuts that run along the rim instead of entering the cell.
        axis = du/length[:,None]
        normal = axis[:,::-1]*[-1.,1.]
        slope = (4*bend/length)[:,None]
        start,end = axis+normal*slope,axis-normal*slope
        def incidence(tangent, ids):
            d = uv[(ids+1)%len(uv)]-uv[ids-1]
            return _cross(d,tangent)/np.maximum(.001,np.linalg.norm(d,axis=1)*np.linalg.norm(tangent,axis=1))
        opening = np.minimum(incidence(start,i),-incidence(end,j))
        valid = (small>=minimum)&(opening>(.12 if compressed else .28 if long else .47))&(observed>=14)&(coverage>=.22)
        # The curved divider contributes signed area and length to both daughters.
        s = np.r_[0.,np.linalg.norm(np.roll(uv,-1,axis=0)-uv,axis=1).cumsum()]
        span = s[j]-s[i]
        arc = length+8./3.*bend**2/length
        q = np.maximum((span+arc)/np.sqrt(child.clip(1)),
                       (s[-1]-span+arc)/np.sqrt((area-child).clip(1)))
        triangle = np.minimum(sides,len(ring)-sides)==1
        valid &= ~triangle | ((opening>.65)&(separation>.36)&(coverage>=.6)&(q<4.65))
        relief = .22 if compressed else 1.
        merit -= relief*(.018 if long else .105)*np.maximum(0.,q-4.45)
        merit -= .16*np.maximum(.85-opening,0)+.18*np.maximum(0.,.39-small/area)
        merit -= .018*(np.maximum(3-sides,0)+np.maximum(3-len(ring)+sides,0))
        merit -= .16*np.maximum(0.,.47-small/typical)
        # Penalize slivers without requiring two regular hexagons in a saddle.
        merit -= relief*(.013 if long else .12)*np.maximum(0.,length/np.sqrt(np.maximum(1.,small))-1.75)
        if compressed:
            merit += .065*((length>np.sqrt(area)) & (coverage>.6) & (small>.26*area))
        for k in np.argsort(-np.where(valid,merit,-np.inf))[:(80 if compressed else 24)]:
            if not valid[k]:
                break
            t = np.linspace(.035,.965,17)[:,None]
            path = uv[i[k]]+t*du[k]+4*t*(1-t)*bend[k]*normal[k]
            distances = np.linalg.norm(path[4:-4,None]-uv[None],axis=2).min(1)
            clearance = (.55 if compressed else .79) if long and coverage[k]>.60 and small[k]>.25*area else 1.45
            if np.mean(distances)<min(clearance,.24*length[k]) or min(distances)<min(.68,.56*clearance):
                continue
            if not region.path.contains_points(path).all():
                continue
            self.rows.append(dict(i=i[k],j=j[k],bend=bend[k],strength=strength[k],rank=merit[k],
                                  length=length[k],small=small[k],area=area,coverage=coverage[k],
                                  separation=separation[k],response=response[k],opening=opening[k],triangle=triangle[k]))

    def apply(self,net,row):
        i,j = row['i'],row['j']
        c = self.cell
        cycle = cycle_edges(net.cells[c])
        owners = self.owners[[i,j]]
        trial,change = poly.split_proposal(net,c,*owners,points=self.xyz[[i,j]],
                                           allow_triangle=bool(row['triangle']))
        for s,k in zip(owners,change['new_corners']):
            _subdivide_curve(net,trial,cycle[s],k)
            trial.saved_curves.pop(cycle[s],None)
        key = change['new_edge']
        a,b = self.uv[[i,j]]
        normal = poly._unit((b-a)[::-1]*[-1.,1.])
        t = np.linspace(0,1,max(3,int(np.ceil(row['length']/.52))+1))[:,None]
        chart = self.region.chart
        nodes = chart.lift(a+t*(b-a)+4*t*(1-t)*row['bend']*normal)
        nodes[[0,-1]] = self.xyz[[i,j]]
        trial.saved_curves[key] = _curve(chart,nodes)
        return trial,change


def _curve(chart,nodes):
    if not np.isfinite(nodes).all():
        raise poly.ChartError('Curve outside patch chart')
    parts,faces = zip(*(chart.line(a,b) for a,b in zip(nodes,nodes[1:])))
    return np.concatenate(parts),np.concatenate(faces)

def join(net,edge):
    """Suppress both triple junctions while retaining their actual perimeter paths."""
    trial,change = poly.merge_proposal(net,edge)
    a,b = change['cell_a'],change['cell_b']
    trial.cell_normals[a] = poly._unit(net.cell_normals[a]+net.cell_normals[b])
    if len(set(net.cells[a]) & set(net.cells[b]))!=2:
        raise ValueError('Multiple contacts')
    for k in edge:
        arms = sorted(x for e in net.edges() if k in e and e!=edge for x in e if x!=k)
        if len(arms)!=2 or k in trial.cells[a] or tuple(arms) in net.edges():
            raise ValueError('Cannot concatenate without losing a neighbor')
        u,v = arms
        pieces = []
        for i,j in [(u,k),(k,v)]:
            old = tuple(sorted((i,j)))
            line,ids = net.edge_line(old)
            pieces.append((line,ids) if i<j else (line[::-1,::-1],ids[::-1]))
            trial.saved_curves.pop(old,None)
        trial.saved_curves[u,v] = tuple(np.concatenate(x) for x in zip(*pieces))
    trial.saved_curves.pop(edge,None)
    return trial,a


def wall(net,edge,field,*,gaps=False):
    """Measure the core of the actual curve with transverse controls at 1 µm."""
    seg,_ = net.edge_line(edge)
    length = np.linalg.norm(seg[:,1]-seg[:,0],axis=1).sum()
    chart = net.chart_for_edge(edge)
    t = .1+.8*(np.arange(18)+.5)/18
    xy = (_edge_sites(net,edge,t)-chart.origin)@chart.basis
    du = np.gradient(xy,axis=0)
    normal = du[:,::-1]*[-1.,1.]/np.linalg.norm(du,axis=1,keepdims=True).clip(.001)
    offsets = np.array([-.18,0,.18,-1.,1.])
    z = chart.sample((xy[:,None]+offsets[:,None]*normal[:,None]).reshape(-1,2),field).reshape(-1,5)
    valid = np.isfinite(z).all(1)
    z = np.nan_to_num(z).clip(0,1.55)
    score,hit = np.array([_response(a,b,c) for a,b,c in zip(z[:,:3]@[.25,.5,.25],z[:,3],z[:,4])]).T
    strength = score.mean()-.11*abs(score[:9].mean()-score[9:].mean())+.125*hit.mean()
    result = dict(length=length,support=strength,covered=hit.mean(),observed=valid.mean())
    if gaps:
        # Count only observed breaks. A missing sample cannot be a dark gap.
        stops = np.flatnonzero(np.r_[True, (hit>0)|~valid, True])
        result['gap'] = (np.diff(stops).max()-1)/len(hit)
    return result


def _check(trial,changed):
    walls = set()
    for c in changed & trial.cells.keys():
        shape = trial.cell_shape(c)
        if not shape['valid'] or shape['area']<5.:
            raise ValueError('Invalid straight cycle')
        PatchRegion(trial,c)
        walls.update(cycle_edges(trial.cells[c]))
    if poly.crossing_edges(trial,selected=walls):
        raise ValueError('Crossing')


def _typical(net):
    areas = {c:net.cell_shape(c)['area'] for c in net.cells}
    return {c:float(np.median([areas[d] for e in cycle_edges(ring)
                              for d in net.edges()[e] if d!=c])) for c,ring in net.cells.items()}

class Review:
    """A fixed evidence set and local length scale, independent of edit order."""
    def __init__(self,net,field,points=None,*,policy=Policy(),protected=()):
        self.field,self.policy = field,policy
        self.protected = set(protected)
        self.scale = _typical(net)
        self.points = np.empty((0,4)) if points is None else np.asarray(points,float)
        if self.points.ndim!=2 or self.points.shape[1]!=4 or not np.isfinite(self.points).all():
            raise ValueError('Expected finite XYZ positions with a fourth confidence column')
        if np.any((self.points[:,3]<0)|(self.points[:,3]>1)):
            raise ValueError('Invalid projection confidence')
        self.prior = policy.prior if len(self.points) else 0.
        self.log = []
        self.next_id = max(net.cells)+1

    def inside(self,net,c,*,region=None):
        if not self.prior:
            return self.points[:0]
        region = region or PatchRegion(net,c)
        near = np.linalg.norm(self.points[:,:3]-region.center,axis=1)<region.radius+.1
        points = self.points[near]
        return points[region.contains(points[:,:3])]

    def _divide(self,net,search,row):
        trial,change = search.apply(net,row)
        b = change['cell_b']
        # Never recycle a dropped ID from a previous merge.
        if self.next_id!=b:
            for d in (trial.cells,trial.source_cells,trial.cell_normals,trial.area_targets):
                if b in d:
                    d[self.next_id] = d.pop(b)
        return trial,self.next_id

    def interiors(self,net,*,depth=3):
        """Revisit both daughters so a long merged basin can contain several cuts."""
        p = self.policy
        todo = [c for c in net.cells if self.protected.isdisjoint(net.cells[c])]
        for level in range(depth):
            queue = []
            for c in todo:
                typical = self.scale[c]
                row = dict(kind='split',level=level,a=c,b=-1,votes=0,accepted=False)
                self.log.append(row)
                try:
                    region = PatchRegion(net,c)
                    votes = self.inside(net,c,region=region)
                    row['votes'] = len(votes)
                    if p.guarded and len(votes)>1:
                        from dataclasses import replace
                        opts = Cuts(net,c,self.field,typical,votes,replace(p,spacing=.30),region=region)
                    else:
                        opts = Cuts(net,c,self.field,typical,votes,p,region=region)
                except ValueError as ex:
                    row['reason'] = str(ex)
                    continue
                row['reason'] = 'no interior path'
                for candidate in opts.rows:
                    rank = candidate['rank']
                    ratio = candidate['area']/typical
                    threshold = (p.split-.205*candidate['separation']
                                 -.055*np.clip(ratio-1.1,0.,1.))
                    if p.expanded and candidate['separation']>.4 and candidate['coverage']>=.61:
                        threshold -= .074
                    ok = (rank>=threshold and candidate['coverage']>=.44 and
                          candidate['strength']>=.19 and
                          (candidate['separation']>.4 or candidate['small']>.32*typical))
                    if p.late:
                        # Reconsider a well-traced path in a dim, unseeded area,
                        # but avoid splitting a vacancy around a lone bright spot.
                        ok = ok and (candidate['separation']>.34 or
                                     (candidate['coverage']>=.83 and candidate['rank']>.36))
                    if row['reason']=='no interior path':
                        row.update(candidate,threshold=threshold,reason='insufficient support')
                    if not ok:
                        continue
                    try:
                        trial,b = self._divide(net,opts,candidate)
                        _check(trial,{k for k in trial.cells if net.cells.get(k)!=trial.cells[k]})
                    except ValueError as ex:
                        row['reason'] = str(ex)
                        continue
                    row.update(candidate,threshold=threshold,b=b,accepted=True,reason='supported path')
                    net = trial
                    self.scale[b] = typical
                    self.next_id += 1
                    queue.extend([c,b])
                    break
            todo = queue
            if not todo:
                break
        return net

    def pairs(self,net,*,level=0):
        """Compare keep, delete and re-cut while holding the exterior curves fixed."""
        p = self.policy
        walls = {e:wall(net,e,self.field) for e,incident in net.edges().items()
                 if len(incident)==2 and self.protected.isdisjoint(e)}
        for edge,w in sorted(walls.items(),key=lambda x:x[1]['support']):
            if edge not in net.edges() or w['observed']<.77:
                continue
            ratio_length = w['length']/max(.01,np.linalg.norm(net.xyz[edge[0]]-net.xyz[edge[1]]))
            detour = p.guarded and ratio_length>1.42
            if w['support']>.52 and not detour:
                continue
            a,b = net.edges()[edge]
            if not self.protected.isdisjoint(net.cells[a]+net.cells[b]):
                continue
            sc = .5*(self.scale[a]+self.scale[b])
            row = dict(kind='pair',level=level,a=a,b=b,u=edge[0],v=edge[1],accepted=False,**w)
            self.log.append(row)
            try:
                union,c = join(net,edge)
                if len(union.cells[c])>14:
                    raise ValueError('complex union')
                region = PatchRegion(union,c)
                votes = self.inside(union,c,region=region)
                opts = Cuts(union,c,self.field,sc,votes,p,pair=True,region=region)
            except ValueError as ex:
                row['reason'] = str(ex)
                continue
            old = w['support']
            aa,ab = (net.cell_shape(k)['area'] for k in (a,b))
            ratio = (aa+ab)/sc
            fragment = np.clip((.65-min(aa,ab)/sc)/.38,0.,1.)
            rank = opts.rows[0]['rank'] if opts.rows else -1.
            row.update(ratio=ratio,votes=len(votes),alternative=rank,reason='keep')
            # In a nucleus-free area, a vacancy on its own carries no information.
            single = self.prior if len(votes)==1 else 0.
            remove = (p.merge-.10 + single*.105 + .11*fragment
                      -.065*max(0.,ratio-1.25))
            if p.expanded and single:
                remove += (.1 if p.guarded else .075)*fragment
            cap = 1.38+.53*single if not p.expanded else 1.38+.64*single
            if (old<remove and ratio<cap and
                    (rank<p.split-.06 or p.expanded and single and old<.13 and rank<.51) and
                    len(votes)<=1 and len(union.cells[c])<=10):
                try:
                    _check(union,{k for k in union.cells if net.cells[k]!=union.cells[k]})
                    shape = union.cell_shape(c)
                    # In a compressed neck both fragments can already be long.
                    # Retain the shape check in the locally scaled metric.
                    improved_shape = p.guarded and shape['cost']<sum(net.cell_shape(k)['cost'] for k in (a,b))
                    if shape['shape_index']<5.55 or improved_shape:
                        net = union
                        self.scale[c] = sc
                        row.update(accepted=True,reason='remove')
                        continue
                except ValueError as ex:
                    row['reason'] = str(ex)
            # Favor an actual alternative path over translating to a bright flank.
            for candidate in opts.rows:
                gain = candidate['rank']-old-.075*candidate['separation']
                if detour:
                    gain += .63*min(.68,ratio_length-1.25)
                dim = (p.guarded and old<.18 and candidate['coverage']>=.61
                       and candidate['small']>.30*sc and candidate['strength']>=.228)
                if p.late and candidate['coverage']>=.6:
                    # In a weak stretch, whole-line coverage matters more than a
                    # single bright crossing or the expected polygon degree.
                    gain += .12*max(0.,candidate['coverage']-w['covered'])
                if (gain<(.048 if dim else p.gain) or candidate['coverage']<.50 or candidate['strength']<(.228 if dim else .24) or
                    candidate['rank']<(.24 if dim else .29) or candidate['separation']<.3 and
                        (candidate['small']<.31*sc or candidate['rank']<(.255 if dim else .365))):
                    continue
                try:
                    trial,child = self._divide(union,opts,candidate)
                    changed = {k for k in trial.cells if net.cells.get(k)!=trial.cells[k]}
                    if p.guarded:
                        def cost(network,ids):
                            return sum(max(0.,abs(len(network.cells[k])-6)-1)**2 for k in ids)
                        increase = cost(trial,changed)-cost(net,(changed-{child})|{a,b})
                        cost_weight = .021 if p.late else .065
                        if gain < (.048 if dim else p.gain)+cost_weight*max(0.,increase):
                            row['reason'] = 'degree cost'
                            continue
                    _check(trial,changed)
                except ValueError as ex:
                    row['reason'] = str(ex)
                    continue
                self.scale[child] = self.scale[c] = sc
                self.next_id += 1
                net = trial
                row.update(accepted=True,reason='replace',child=child,new_support=candidate['strength'],
                           gain=gain,separation=candidate['separation'])
                break
        return net
