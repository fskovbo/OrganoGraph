"""Paired evidence for possible second-layer nuclei. Never merge or delete rows."""
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from ..projection.lateral import unit, dot
from ..projection.membrane_tracking import _basis


def profiles(volume, start, end):
    """Sample a cylinder along each pair in physical coordinates on the raw Bcat TIFF."""
    direction = unit(end-start)
    angles = np.arange(8)*np.pi/4
    rings = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    disc = np.vstack((np.zeros((1,2)), .9*rings, 1.65*rings))
    offsets = disc @ _basis(direction)
    line = start[:, None] + np.linspace(0., 1., 33)[None, :, None]*(end-start)[:, None]
    xyz = line[:, :, None]+offsets[:, None]
    voxels = (xyz-volume['origin_xyz'])/volume['spacing_zyx'][::-1]
    return map_coordinates(volume['image'], np.moveaxis(voxels[..., ::-1], -1, 0), order=1,
                           output=float, cval=np.nan)


def separator(values):
    """Require an interior peak above both caps, shared by many parallel rays."""
    smooth = (values[:, :-2]+2*values[:, 1:-1]+values[:, 2:])/4
    base = np.maximum(smooth[:, :4].mean(1), smooth[:, -4:].mean(1))
    rise = (smooth[:, 6:-6]-base[:, None])/np.maximum(base[:, None], 1.)
    valid = np.isfinite(rise).all(axis=1)
    score = np.ma.median(np.ma.masked_invalid(rise), axis=2).filled(-np.inf)
    peak = score.argmax(axis=1)
    rows = np.arange(len(peak))
    contrast = score[rows, peak]
    fraction = (rise[rows, peak] >= .15).mean(axis=1)
    return contrast, fraction, valid.mean(axis=1)


def layer_pairs(basal, apical, volume):
    """Use original endpoints, before any subdivision. All metrics are diagnostics."""
    raw = apical['nuclei_xyz'].astype(float)
    outside = basal[list('xyz')].to_numpy()
    inside = apical['projected_xyz']
    depth = basal.projection_um.to_numpy()
    ratio = basal.depth_ratio.to_numpy()
    ap_depth = apical['distance_um']
    i, j = cKDTree(raw).query_pairs(18., output_type='ndarray').T
    i, j = np.where(depth[i] < depth[j], i, j), np.where(depth[i] < depth[j], j, i)
    # i is nearer the basal surface, j is deeper. Require reversed depth order
    # at the lumen and a displacement along the local through-tissue axis.
    gap, reverse = depth[j]-depth[i], ap_depth[i]-ap_depth[j]
    axis = unit(inside-outside)
    delta = raw[j]-raw[i]
    distance = np.linalg.norm(delta, axis=1)
    axial = dot(unit(axis[i]+axis[j]), delta)
    alignment = axial/distance.clip(1.e-6)
    lateral = np.sqrt(np.maximum(0., distance**2-axial**2))
    db = np.linalg.norm(outside[i]-outside[j], axis=1)
    da = np.linalg.norm(inside[i]-inside[j], axis=1)
    bc = basal.containing_patch.to_numpy()
    ac = apical['direct'].patch_id.to_numpy()
    hit = apical['reason'] == 'hit'
    use = ((gap >= 4.) & (reverse >= 2.) & (distance >= 4.5) & (ratio[j] >= 1.35)
           & (alignment >= .68) & (lateral <= 5.) & (dot(axis[i], axis[j]) >= .55)
           & (db <= 7.) & (da <= 9.) & hit[i] & hit[j])
    df = pd.DataFrame(dict(outer=i, inner=j, depth_ratio=ratio[j], basal_gap_um=gap,
                           apical_gap_um=reverse, axial_cosine=alignment, offset_um=lateral,
                           basal_spacing_um=db, apical_spacing_um=da, distance_um=distance,
                           shared_basal=(bc[i] == bc[j]) & (bc[i] >= 0),
                           shared_apical=(ac[i] == ac[j]) & (ac[i] >= 0)))
    df = df.loc[use].sort_values(['inner','outer']).reset_index(drop=True)
    if len(df):
        df['rise'], df['disc_support'], df['coverage'] = separator(
            profiles(volume, raw[df.outer], raw[df.inner]))
    else:
        df[['rise','disc_support','coverage']] = np.nan
    return df


def classify(pairs):
    """Distinguish alignment from an observed separating membrane. No forced pairing."""
    p = pairs.copy()
    close = (p.basal_spacing_um < 4.5) | (p.apical_spacing_um < 3.2) | p.shared_basal | p.shared_apical
    aligned = ((p.axial_cosine >= .87) & (p.offset_um < 3.8) & (p.depth_ratio >= 1.5)
               & (p.apical_gap_um >= 3.5) & (p.basal_gap_um >= 5.))
    p['sheet'] = (p.coverage >= .9) & (p.rise >= .2) & (p.disc_support >= .55)
    p['candidate'] = close & aligned
    # Rank potential partners using geometry and cross-sectional evidence.
    # An almost equally good partner prevents promotion to the highest tier.
    p['score'] = (2*p.axial_cosine - p.offset_um/4 - (p.apical_spacing_um+p.basal_spacing_um)/15
                  + .25*p.shared_basal + .25*p.shared_apical + .5*p.disc_support)
    ranked = p[p.candidate].sort_values('score', ascending=False, kind='stable')
    p['best'] = False
    p['likely'] = False
    used = set()
    for row in ranked.itertuples():
        i, j = row.outer, row.inner
        if i in used or j in used:
            continue
        p.loc[row.Index, 'best'] = True
        used.update((i, j))
        competitors = ranked[(ranked.index != row.Index)
                             & (ranked.outer.isin([i, j]) | ranked.inner.isin([i, j]))]
        isolated = competitors.empty or row.score-competitors.score.max() >= .20
        p.loc[row.Index, 'likely'] = isolated and row.sheet
    return p


def flag_rows(basal, pairs):
    """Do not overwrite existing depth flags. Links are provisional, with explicit roles."""
    labels = np.select([~basal.valid, basal.second_layer_flag],
                       ['no basal projection', 'depth only'], default='no pair evidence').astype(object)
    partner = np.full(len(basal), '', dtype=object)
    role = np.full(len(basal), '', dtype=object)
    for row in pairs.loc[pairs.best].itertuples():
        i, j = row.outer, row.inner
        labels[[i, j]] = 'likely pair' if row.likely else 'possible pair'
        partner[[i, j]] = basal.cell_id.iloc[[j, i]].to_numpy()
        role[[i, j]] = ['basal-facing', 'apical-facing']
    return pd.DataFrame(dict(layer_evidence=labels, partner_id=partner, pair_role=role))
