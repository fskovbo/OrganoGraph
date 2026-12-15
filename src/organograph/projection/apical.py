"""Sample from the lumen into epithelium, independently of basal assignments."""
from types import SimpleNamespace

import numpy as np

from .binarize import local_surface_statistics
from .contrast import equalize_surface_contrast
from .volume import project_volume_to_surface, reduce_surface_profiles


def project_nuclei(mesh, nuclei_xyz):
    """Project to triangle interiors, edges or vertices. Keep coincident projections."""
    import igl

    xyz = np.asarray(nuclei_xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Nuclei must be finite XYZ points in the mesh coordinate frame")
    signed, face, projected, _ = igl.signed_distance(
        xyz, mesh.v, mesh.f, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)
    return dict(projected_xyz=projected, face=face, distance_um=np.abs(signed),
                inside_lumen=signed < -1e-7)


def sample_apical(mesh, image, labels, label_id, *, spacing_zyx, origin_xyz,
                  subdivisions=1, max_depth_um=8., step_um=.25):
    """Optionally add sampling sites within existing triangles without moving the surface."""
    import igl

    if subdivisions not in (0, 1, 2):
        raise ValueError("Use 0, 1 or 2 subdivisions")
    v, f = igl.upsample(mesh.v, mesh.f, subdivisions) if subdivisions else (mesh.v, mesh.f)
    np.testing.assert_allclose(v[:len(mesh.v)], mesh.v)
    sampling_mesh = SimpleNamespace(v=v, f=f)
    sample = project_volume_to_surface(
        sampling_mesh, image, spacing_zyx=spacing_zyx, origin_xyz=origin_xyz, step_um=step_um,
        depths_um=(max_depth_um,), labels_zyx=labels, label_id=label_id,
        direction='outward', return_profiles=True)
    return dict(sample_xyz=v, sample_faces=f, profiles=sample['profiles'],
                offsets_um=sample['offsets_um'], normals_xyz=sample['normals_xyz'])


def apical_band(record, band_um, *, target_contrast):
    """Depth mean and local gain using the basal pipeline's background definition."""
    band = reduce_surface_profiles(record['profiles'], record['offsets_um'],
                                   min_depth_um=band_um[0], max_depth_um=band_um[1])
    mesh = SimpleNamespace(v=record['sample_xyz'], f=record['sample_faces'])
    stats = local_surface_statistics(mesh, band['mean'])
    equalized = equalize_surface_contrast(band['mean'], stats, target_contrast=target_contrast)
    return dict(mean=band['mean'], coverage=band['coverage'], equalized=equalized['equalized'])
