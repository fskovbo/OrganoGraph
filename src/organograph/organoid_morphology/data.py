"""Audited adapters for the repaired crypt export and complete parent organoids."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from organograph.crypt_morphology.datasets import load_hks_parent
from organograph.crypt_morphology.radial_metrics import load_export_patch
from organograph.crypt_morphology.radial_representation import load_radial_representation
from organograph.crypt_morphology.condition_policy import MIN_CRYPT_CELLS, policy_metadata


def default_export():
    return Path(__file__).resolve().parents[4]/'NicoleData/CryptCaps/degree_16_smoothed_repaired'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_cohort(export=None, *, prepared=None, skeleton=None):
    export = Path(export or default_export())
    parent = export.parents[2]
    prepared = Path(prepared or parent/'CryptEncoding/artifacts/datasets/physical_repaired_min10_depth75_v1')
    skeleton = Path(skeleton or export.parents[1]/'skeleton_primitives/manifest.csv')
    # NicoleData/CryptCaps/export -> NicoleData is parents[1]; LearningOrganoids parents[2].
    policy = json.loads((export/'conditions_depth75_v1/settings.json').read_text())
    if policy['policy'] != policy_metadata():
        raise ValueError('Condition policy differs from the active crypt cohort')
    radial = pd.read_csv(export/'radial_v1/manifest.csv', dtype={'dataset': str}).query("variant=='baseline'").copy()
    conditions = pd.read_csv(export/'conditions_depth75_v1/conditions.csv', dtype={'dataset': str}).query("variant=='baseline'")
    radial = radial.merge(conditions[['sample_id', 'n_cells', 'composition_n_cells', 'condition_valid']], on='sample_id', how='left', validate='one_to_one')
    training = pd.read_csv(prepared/'samples.csv')
    if training.groupby('organoid_id').split.nunique().gt(1).any():
        raise ValueError('Prepared organoid split is inconsistent')
    split = training.drop_duplicates('organoid_id').set_index('organoid_id').split
    screening = pd.read_csv(skeleton, dtype={'dataset': str}).set_index(['dataset', 'label_uid'])
    rows = []
    for organoid, g in radial.groupby('organoid_id', sort=True):
        r = g.iloc[0]; reasons = []
        key = (r.dataset, r.label_uid)
        screened = key in screening.index
        has_branches = bool(screening.loc[key, 'has_branches']) if screened else None
        if not screened: reasons.append('missing_branch_screen')
        elif has_branches: reasons.append('branched_organoid')
        if not g.status.eq('ok').all() or not g.training_eligible.eq(True).all(): reasons.append('incomplete_radial_geometry')
        if g.n_cells.isna().any() or g.n_cells.lt(MIN_CRYPT_CELLS).any(): reasons.append('crypt_below_minimum_or_missing_cells')
        if not g.condition_valid.eq(True).all() or not g.composition_n_cells.gt(0).all(): reasons.append('invalid_crypt_condition')
        if organoid not in split.index: reasons.append('absent_from_frozen_split')
        rows.append(dict(organoid_id=organoid, dataset=r.dataset, timepoint=r.timepoint, label_uid=r.label_uid,
            n_crypts=len(g), split=split.get(organoid, ''), eligible=not reasons, exclusion=';'.join(reasons),
            has_branches=has_branches, skeleton_n_crypts=screening.loc[key, 'n_crypts'] if screened else np.nan))
    return pd.DataFrame(rows), radial


def load_organoid(export, rows, *, variant='baseline'):
    """Load repaired parent and source masks; check every cap/radial identity."""
    export = Path(export); radial_root = export/'radial_v1'
    if variant != 'baseline':
        all_rows = pd.read_csv(radial_root/'manifest.csv')
        rows = all_rows[all_rows.family_id.isin(rows.family_id)&all_rows.variant.eq(variant)].copy()
    rows = rows.sort_values('crypt_index')
    patches, reps, metadata, fingerprints = [], [], [], []
    for r in rows.itertuples():
        if r.status != 'ok': raise ValueError('Unavailable radial source: '+r.sample_id)
        path = radial_root/r.source_path
        if sha256(path) != r.source_sha256: raise ValueError('Source cap fingerprint changed')
        patch, _, info = load_export_patch(path); meta = info['metadata']
        if meta['sample_id'] != r.sample_id: raise ValueError('Cap identity mismatch')
        patches.append(patch); metadata.append(meta)
        reps.append(load_radial_representation(radial_root/r.path))
        fingerprints.append(dict(sample_id=r.sample_id, cap_path=str(path.resolve()), cap_sha256=sha256(path),
                                 radial_path=str((radial_root/r.path).resolve()), radial_sha256=sha256(radial_root/r.path)))
    if not metadata: raise ValueError('No crypts')
    vertices, faces, _, _, parent_meta = load_hks_parent(metadata[0])
    if any(x['mesh_geometry_sha256'] != parent_meta['mesh_geometry_sha256'] for x in metadata):
        raise ValueError('Parent geometry differs from crypt export')
    segmentation = Path(metadata[0]['segmentation_path'])
    if sha256(segmentation) != metadata[0]['segmentation_sha256']: raise ValueError('Segmentation fingerprint changed')
    with np.load(segmentation, allow_pickle=True) as z:
        masks = [np.asarray(ids, int) for ids in z['crypts_ll'] if len(ids)]
    if len(masks) != len(rows): raise ValueError('Incomplete HKS decomposition')
    return dict(vertices=vertices, faces=faces, memberships=masks, patches=patches, crypts=reps,
                metadata=metadata, fingerprints=fingerprints, rows=rows)
