"""Selected ten physical crypt descriptors, including elliptical unevenness.

The original compact registry remains available for historical artifacts.
Missing section measurements stay missing; zero bending/offset is valid.
"""
import numpy as np
from .morphometrics import FEATURES as COMPACT_FEATURES
from .shape_descriptors import DescriptorConfig, mesh_shape_descriptors
from .elliptical_unevenness import mesh_elliptical_unevenness

SCHEMA = 'selected_crypt_morphology_v2'
FEATURES = {key: COMPACT_FEATURES[key] for key in
            ['elongation', 'flatness', 'hemisphere_compactness', 'transverse_rms_size']}
FEATURES.update({
    'opening_aspect_ratio': ('opening', 'log', 'Minor/major semiaxis of the opening area-moment ellipse'),
    'body_to_opening_radius': ('profile', 'log', 'Maximum sampled interior section radius / opening radius'),
    'widest_position_s': ('profile', 'identity', 'Widest sampled location; s=0 deep, s=1 opening'),
    'lateral_offset_relative': ('asymmetry', 'log1p', 'Membrane centroid offset from opening-normal axis / depth'),
    'centroid_bending_relative': ('bending', 'log1p', 'Section-centroid trajectory RMS deviation from its chord / depth'),
    'elliptical_unevenness': ('unevenness', 'log1p', 'Weighted RMS fractional radial deviation from section moment ellipses'),
})
LABELS = dict(zip(FEATURES, ['Elongation', 'Global flatness', 'Hemisphere compactness',
    'Transverse RMS size', 'Opening aspect ratio', 'Body/opening radius', 'Widest position',
    'Lateral offset', 'Centroid bending', 'Elliptical unevenness']))


def transform_features(values, names):
    """Descriptor-specific transforms; preserve legitimate zeros and missingness."""
    x = np.asarray(values, float)
    if x.ndim != 2 or x.shape[1] != len(names):
        raise ValueError('One column per descriptor required')
    result = np.full_like(x, np.nan)
    for j, name in enumerate(names):
        transform = FEATURES[name][1]
        good = np.isfinite(x[:, j]) & (x[:, j] > 0 if transform == 'log' else x[:, j] >= 0)
        if name == 'widest_position_s':
            good &= x[:, j] <= 1
        if transform == 'log': result[good, j] = np.log(x[good, j])
        elif transform == 'log1p': result[good, j] = np.log1p(x[good, j])
        else: result[good, j] = x[good, j]
    return result


def mesh_morphometrics(vertices, faces, boundary):
    values, audit, _ = mesh_shape_descriptors(vertices, faces, boundary, config=DescriptorConfig(), roughness=False)
    unevenness, _, _ = mesh_elliptical_unevenness(vertices, faces, boundary)
    values['elliptical_unevenness'] = unevenness['elliptical_unevenness']
    audit.update(schema=SCHEMA, unevenness_weight_coverage=unevenness['weight_coverage'],
                 unevenness_n_sections=unevenness['n_valid_sections'], unevenness_status=unevenness['status'])
    audit.pop('timing_ms', None)
    return {name: values[name] for name in FEATURES}, audit
