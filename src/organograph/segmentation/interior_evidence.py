"""Review-only evidence for layering, possible terminations and uncertain routes."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..projection.interior_membranes import dot, components

XYZ = ['x','y','z']
NORMAL = ['nx','ny','nz']


def transverse(d,*,angle=.68,contrast=.16):
    return ((d.basal_um>=3.) & (d.apical_um>=3.) & (d.observed>=.95) &
            (d.cosine>=.76) & (d.tensor_cosine>=angle) & (d.coherence>=.45) &
            (d.rise>=contrast) & (d.ring>=contrast) & (d.coverage>=.58) &
            (d.opposed>=.33) & (d.outer>=.25))


def independent_sites(first,second):
    """Support on offset sampling lattices. Nearby crossings are not independent cells."""
    sites = pd.concat([frame.loc[transverse(frame)].assign(grid=k)
                       for k,frame in enumerate([first,second])],ignore_index=True)
    sites['group'] = components(sites[XYZ].to_numpy(),sites[NORMAL].to_numpy())
    return sites


def corroborate(d,sites):
    x,n = d[XYZ].to_numpy(),d[NORMAL].to_numpy()
    pos,norm = sites[XYZ].to_numpy(),sites[NORMAL].to_numpy()
    def compare(i,j,y,m):
        delta = x[i]-y[j]
        return ((dot(n[i],m[j])>.79)&(abs(dot(n[i],delta))<.86)&(abs(dot(m[j],delta))<.86))
    links = cKDTree(x).sparse_distance_matrix(cKDTree(pos),1.85,output_type='coo_matrix')
    i,j = links.row,links.col
    ok = compare(i,j,pos,norm)
    i,j = i[ok],j[ok]
    support = np.zeros((len(d),2),int)
    np.add.at(support,(i,sites.grid.to_numpy()[j]),1)
    group = np.full(len(d),-1)
    order = np.argsort(links.data[ok],kind='stable')
    rows,first = np.unique(i[order],return_index=True)
    group[rows] = sites.group.to_numpy()[j[order[first]]]
    d['sheet_id'] = group
    d['grid_votes'] = (support>0).sum(1)
    d['sheet_sites'] = d.sheet_id.map(sites.group.value_counts()).fillna(0).astype(int)
    # Substantial movement of the centerline should not create a new membrane.
    p,q = cKDTree(x).query_pairs(1.7,output_type='ndarray').T
    i,j = np.r_[p,q],np.r_[q,p]
    ok = compare(i,j,x,n) & d.transverse.to_numpy()[j]
    src,other = d.i.to_numpy(),d.j.to_numpy()
    same = (src[i]==src[j]) | (other[i]==src[j]) | (src[i]==other[j])
    different = (d.method.to_numpy()[i]!=d.method.to_numpy()[j])
    d['repeated'] = np.bincount(i[ok&same&different],minlength=len(d))>0


def classify(measured,sites,*,angle=.68,contrast=.16,barrier=.18):
    """Separate an observed sheet, an aligned pair and a blocked continuation.

    Neither previous depth flags, active status, patch occupancy nor a learned
    organoid-specific parameter is used as evidence in these decisions.
    """
    d = measured.copy().reset_index(drop=True)
    d['transverse'] = transverse(d,angle=angle,contrast=contrast)&(d.nearest_um>=1.9)
    corroborate(d,sites)
    pair = d.method.eq('pair')
    d['increase'] = d[['apical_gain','basal_gain']].max(axis=1)
    d['bypass_peak'] = d[['apical_detour','basal_detour']].max(axis=1)
    d['contracted'] = d[['apical_narrow','basal_narrow']].max(axis=1)
    d['reproduced'] = (d.grid_votes==2) | ((d.grid_votes>=1)&d.repeated)
    aligned = ((d.along_um>=4.5)&(d.offset_um<=4.5)&(d.offset_um<.76*d.along_um)
               &(d.bracket>=1.85)&(d.basal_gap>=3.5)&(d.apical_gap>=3.))
    # A thin, inclined lateral wall can easily separate two neighboring nuclei.
    # Require axial ordering at both ends, plus corroboration away from their line.
    d['layer'] = pair & aligned & d.transverse & (d.reproduced | (d.repeated & (d.increase>=barrier)))
    # Additional tracks may touch the same extended interface. Preserve
    # these contacts without manufacturing one-to-one partner identities.
    groups = d.loc[d.layer & (d.sheet_id>=0),'sheet_id']
    d['regional'] = (~pair & d.transverse & d.reproduced & (d.sheet_sites>=6)
                     & d.sheet_id.isin(groups) & (d.increase>=barrier))
    d['stronger'] = (d.layer & (d.tensor_cosine>=.78) & (d.offset_um<=3.5)
                     & (d.increase>=barrier) & (d.coverage>=.75) & d.reproduced
                     & (d.apical_miss<2.8) & (d.basal_miss<2.8))
    # Flag an early endpoint only if the crossing is hard to avoid. Separate
    # a taper with opposing walls from a broad sheet without a measured partner.
    interior = (d.basal_um>=3.5)&(d.apical_um>=3.5)&(d.nearest_um>=2.)
    blocked = (d.increase>=barrier)&(d.bypass_peak>=.28)
    taper = ((d.contracted>=4)&(d[['basal_drop','apical_drop']].max(1)>=1.25)
             &(d[['basal_diameter','apical_diameter']].min(1)<3.8)&(d.increase>=.23))
    cap = d.transverse & d.reproduced & (d.repeated | (d.sheet_sites>=6))
    d['end'] = ~pair & interior & blocked & (taper | cap)
    d['taper'] = d.end & taper
    d['side_crossing'] = ((d.method=='full') & interior & (d.tensor_cosine<.57)
                          & (d.coherence>.5)&(d.rise>.26)&(d.coverage>=.67))
    d['quality'] = (d.tensor_cosine+d.coherence+d.coverage+d.outer+.5*d.repeated
                    +.4*d.grid_votes+d.increase.fillna(0).clip(0,1))
    return d


def flags(nuclei,d):
    """One row per measured nucleus. Preserve every possible partner in the event table."""
    t = nuclei.copy().reset_index(drop=True)
    if t.artificial.any() or not t.cell_id.is_unique:
        raise ValueError('Only unique measured nuclei can receive image evidence')
    pairs = d[d.layer].sort_values(['stronger','quality'],ascending=False)
    t['layer'] = t.index.isin(pd.concat([pairs.i,pairs.j]))
    t['stronger'] = t.index.isin(pd.concat([pairs.i[pairs.stronger],pairs.j[pairs.stronger]]))
    t['sheet_seen'] = t.index.isin(d.loc[d.transverse & d.reproduced & (d.j<0),'i'])
    t['regional'] = ~t.layer & t.index.isin(d.loc[d.regional,'i'])
    t['side_crossing'] = t.index.isin(d.loc[d.side_crossing,'i'])
    t['layer_role'] = np.select([t.index.isin(pairs.i)&t.index.isin(pairs.j),
                                t.index.isin(pairs.i),t.index.isin(pairs.j)],
                               ['both','basal','apical'],default='')
    t['partners'] = ''
    t['event'] = -1
    for toward in ('basal','apical'):
        use = d.end & d.to_apical.eq(toward=='apical')
        t['end_toward_'+toward] = t.index.isin(d.loc[use,'i'])
    t['end_only'] = ~t.layer & (t.end_toward_basal | t.end_toward_apical)
    t['flag'] = np.select([t.stronger,t.layer,t.end_only & t.end_toward_basal & t.end_toward_apical,
                           t.end_only & t.end_toward_basal,t.end_only,t.side_crossing,t.sheet_seen,t.crowded],
                          ['layer + barrier','possible layer','both ends uncertain','possible end toward basal',
                           'possible end toward apical','lateral crossing','sheet only','crowding only'],
                          default='no flag')
    t.loc[t.regional & ~t.end_only,'flag'] = 'regional sheet'
    for mask in [~d.method.eq('pair'),d.transverse & (d.j<0),d.side_crossing,d.regional,d.end]:
        best = d.loc[mask].sort_values('quality',ascending=False).drop_duplicates('i')
        t.loc[best.i,'event'] = best.index.to_numpy()
    for i in t.index[t.layer]:
        rows = pairs[(pairs.i==i)|(pairs.j==i)]
        t.at[i,'event'] = rows.index[0]
        other = np.where(rows.i==i,rows.j,rows.i)
        t.at[i,'partners'] = '|'.join(t.cell_id.iloc[np.unique(other)].astype(str))
    return t
