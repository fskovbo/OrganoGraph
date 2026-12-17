"""Fixed physical checkpoints for comparing polygon fits with different topology."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..projection.membrane_tracking import _basis
from .curvature_fit import strata


def ridges(surface, normals, values):
    """Fixed ridge sites from both flanks, using no fitted edge coordinates.

    Require elevated contrast at the vertex and local prominence relative to
    both sides of the putative wall. The two columns are scored separately.
    """
    tree = cKDTree(surface.v)
    basis = _basis(normals)
    best = np.full_like(values, -np.inf)
    for theta in np.arange(6)*np.pi/6:
        d = np.cos(theta)*basis[:, 0]+np.sin(theta)*basis[:, 1]
        xy = surface.v[:, None]+np.array([-1.15, 1.15])[:, None]*d[:, None]
        dist, idx = tree.query(xy, k=3)
        w = np.maximum(.05, dist)**-2
        flanks = np.sum(values[idx]*w[..., None], axis=2)/w.sum(2)[..., None]
        best = np.fmax(best, values-flanks.max(axis=1))
    # Weight by surface element so dense mesh regions do not dominate.
    return np.where((values>=.42)&(best>=.13), np.minimum(.5, best), 0.)*surface.area[:,None]


def boundary_samples(surface, labels):
    a,b = labels[surface.edges].T
    active = (a!=b)&(a>=0)&(b>=0)
    return surface.midpoints[active], surface.dual_length[active]


def curves(net):
    """Use arc-length-weighted surface samples, including every triangle piece."""
    segments, edges = [], []
    for i,edge in enumerate(net.edges()):
        seg,_ = net.edge_line(edge)
        segments.extend(seg)
        edges.extend([i]*len(seg))
    line = np.array(segments)
    length = np.linalg.norm(line[:,1]-line[:,0], axis=1)
    return line.mean(1), length, np.asarray(edges)


def dense(segments, step=.2):
    """Integrate each clipped line at ≤ step µm so extra curve nodes convey no bonus."""
    if step<=0:
        raise ValueError('Sample spacing must be positive')
    vec = segments[:,1]-segments[:,0]
    length = np.linalg.norm(vec,axis=1)
    count = np.maximum(1,np.ceil(length/step).astype(int))
    idx = np.repeat(np.arange(len(count)),count)
    first = np.cumsum(count)-count
    t = (np.arange(len(idx))-first[idx]+.5)/count[idx]
    return segments[idx,0]+t[:,None]*vec[idx],length[idx]/count[idx],idx


def _mean(values, weights):
    return np.average(values, weights=weights) if weights.sum()>0 else np.nan


class Alignment:
    """Compare fitted and observed sides symmetrically at a fixed physical tolerance."""
    def __init__(self, surface, frame, sites):
        self.surface = surface
        self.vertex = cKDTree(surface.v)
        self.K = frame['k'].prod(1)
        self.weight = sites
        self.trees = [cKDTree(surface.v[w>0]) for w in sites.T]

    def evaluate(self, xyz, length, edges=None):
        d = self.K[self.vertex.query(xyz)[1]]
        preds = cKDTree(xyz)
        i = self.weight.max(1)>0
        distance = preds.query(self.surface.v[i])[0]
        predicted_groups, site_groups = strata(d), strata(self.K[i])
        rows = []
        reports = {}
        for j, layer in enumerate(('optimized', 'deep')):
            error = self.trees[j].query(xyz)[0]
            if edges is not None:
                reports[layer] = np.bincount(edges, weights=length*np.minimum(error, 3.)) / (
                    np.bincount(edges, weights=length).clip(1.e-6))
            for group in ['all','K < -0.001',*np.unique(strata(self.K))]:
                w,ref = length,self.weight[i,j]
                if group=='K < -0.001':
                    w,ref = w*(d<-.001),ref*(self.K[i]<-.001)
                elif group!='all':
                    w,ref = w*(predicted_groups==group),ref*(site_groups==group)
                hit = _mean(error<=.95, w)
                found = _mean(distance<=.95, ref)
                rows.append(dict(group=group, layer=layer, length=w.sum(), within=hit,
                                 covered=found, harmonic=2*hit*found/max(1.e-9,hit+found),
                                 error_um=_mean(np.minimum(error,3.), w),
                                 missed_um=_mean(np.minimum(distance,3.), ref)))
        return pd.DataFrame(rows), pd.DataFrame(reports)



def network_scores(net, metric, positions=None):
    """Report each side, patch and curvature bin. Optional projections are audit only."""
    from . import nucleus_assignment as na
    xyz, length, ids = curves(net)
    summary, edges = metric.evaluate(xyz, length, ids)
    ij = np.array(list(net.edges()))
    edges[['i','j']] = ij
    edges['length'] = np.bincount(ids, weights=length)
    edges['K'] = np.bincount(ids, weights=metric.K[metric.vertex.query(xyz)[1]]*length)/edges.length
    neighbors = list(net.edges().values())
    edges[['left','right']] = np.array(neighbors)
    pairs = pd.concat([edges.assign(patch=edges[k]) for k in ('left','right')])
    fields = ['length','optimized','deep']
    for k in fields[1:]:
        pairs[k] *= pairs.length
    cells = pairs.groupby('patch')[fields].sum()
    for k in fields[1:]:
        cells[k] /= cells.length
    centers = [np.mean([net.xyz[j] for j in net.cells[c]],0) for c in cells.index]
    cells['K'] = metric.K[metric.vertex.query(centers)[1]]
    cells['sides'] = [len(net.cells[c]) for c in cells.index]
    cells['area'] = [net.cell_shape(c)['area'] for c in cells.index]
    cells['group'] = strata(cells.K)
    if positions is not None:
        index = na.PatchIndex(net)
        owner, hits = index.locate(positions)
        cells['occupancy'] = pd.Series(owner).value_counts().reindex(cells.index, fill_value=0)
        summary['ambiguous'] = (hits!=1).sum()
    for group in summary.group.unique():
        selected = cells if group=='all' else cells[cells.K<-.001] if group=='K < -0.001' else cells[cells.group==group]
        mask = summary.group==group
        summary.loc[mask, ['patches','degree','tiny']] = [
            len(selected), selected.sides.between(5,7).mean(), (selected.area<12).sum()]
        if positions is not None:
            summary.loc[mask, ['single','crowded','vacant']] = [
                (selected.occupancy==1).sum(),(selected.occupancy>1).sum(),(selected.occupancy==0).sum()]
    return summary, edges, cells.reset_index()


def displace(net, metric, limit=60, seed=121):
    """Shift disjoint, well-supported sides on copies. Rebuild anchors to blind the fit."""
    from . import membrane_alignment as ma
    from ..projection.lateral import unit
    rng = np.random.default_rng(seed)
    pool = []
    for edge in net.edges():
        a,b = [net.xyz[k] for k in edge]
        if np.linalg.norm(b-a)<2.8 or net.edge_stats(edge)['support']<.85:
            continue
        K = metric.K[metric.vertex.query((a+b)/2)[1]]
        pool.append((edge,K))
    rng.shuffle(pool)
    pool.sort(key=lambda t: t[1]>=-.001)
    ids = np.asarray(net.used_corners())
    delta = np.zeros((len(ids),2))
    selected, used = {},set()
    for edge,K in pool:
        if used.intersection(edge) or (K<-.001 and len(selected)>=limit//2):
            continue
        a,b = [net.xyz[k] for k in edge]
        n = net.chart_for_edge(edge).normal
        cross = unit(np.cross(n,b-a))*rng.choice([-1.,1.])
        for k in edge:
            delta[ids==k] = cross@net.node_charts[k].basis
        selected[edge] = K,cross
        used.update(edge)
        if len(selected)>=limit:
            break
    altered = ma.apply_motion(net, ids, delta, limit=2.8)
    for k in ids:
        point = altered.xyz[k].copy()
        altered.anchors[k] = point
        altered.coordinates[k] = np.zeros(2)
        altered.node_charts[k] = net.geometry.chart(point,4.5)
    altered.edge_charts = {}
    return altered,selected


def displacement_errors(base, trial, selected):
    """Normal component of the displacement of the central 70% of a known side."""
    from .nucleus_assignment import _edge_sites
    records = []
    for edge,(K,n) in selected.items():
        a,b = [_edge_sites(net,edge,np.linspace(.15,.85,15)) for net in (base,trial)]
        records.append(dict(i=edge[0], j=edge[1], K=K, error_um=np.mean(abs((b-a)@n))))
    return pd.DataFrame(records)

