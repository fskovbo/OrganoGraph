"""Registration diagnostics only. Inputs are measured nuclei, never candidate detections."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def _samples(field, xyz, offsets, spacing, origin):
    coords = (xyz[None] + offsets[:, None] - origin)[..., ::-1]/spacing
    return map_coordinates(field, coords.transpose(2, 0, 1), order=1, cval=np.nan)


def scan(bcat, dapi, measured_xyz, registration, *, spacing_zyx, origin_xyz, validation=False):
    """Scan raw Bcat near nuclei in 3D. Reserve DAPI for an independent readout.

    Coarse sampling bounds memory. Use the same fully covered nuclei for every
    offset. Eight spatial blocks expose local disagreement with a global fit.
    """
    if bcat.ndim != 3 or (dapi is not None and bcat.shape != dapi.shape):
        raise ValueError('Expected matching ZYX volumes')
    xyz = np.asarray(measured_xyz, float)
    spacing = np.asarray(spacing_zyx, float)
    origin = np.asarray(origin_xyz, float)
    step = np.maximum(1, np.rint(.55/spacing).astype(int))
    select = tuple(slice(None,None,j) for j in step)
    spacing = spacing*step
    delta = np.asarray(registration.offset_xyz_um or (0.,0.,0.))
    xy = np.arange(-12,13)*.4
    z = np.arange(-4,5)*.6
    grid = np.stack(np.meshgrid(xy,xy,z,indexing='ij'),axis=-1).reshape(-1,3)
    probes = np.stack([np.zeros(3),delta,-delta])
    extent = np.maximum(abs(grid).max(0),abs(delta))[::-1]
    u = (xyz-origin)[:,::-1]
    use = ((u >= extent) & (u <= (np.array(bcat[select].shape)-1)*spacing-extent)).all(axis=1)
    if use.sum() < 8:
        raise ValueError('Insufficient nuclei with complete registration windows')
    kept = xyz[use]
    blocks = (kept >= np.median(kept,axis=0)) @ np.array([1,2,4])
    field = gaussian_filter(bcat[select].astype('f'),.65/spacing)
    b = _samples(field, kept, probes, spacing, origin)
    # Normalize by the local background before pooling bright and dim regions.
    bg = gaussian_filter(field,2.4/spacing)
    field = (bg-field)/np.maximum(bg,1.)
    scores = np.vstack([_samples(field, kept, offsets, spacing, origin)
                        for offsets in np.array_split(grid, 48)])
    scores = scores.clip(-1.,1.)
    mean = scores.mean(1)
    optimum = grid[np.argmax(mean)]
    block_best = np.full((8,3), np.nan)
    for k in range(8):
        if (blocks==k).sum() >= 10:
            block_best[k] = grid[scores[:,blocks==k].mean(1).argmax()]
    del field, bg
    if validation:
        return grid, scores, blocks
    d = None if dapi is None else _samples(gaussian_filter(dapi[select].astype('f'),1.3/spacing),
                                            kept, probes, spacing, origin)
    return dict(use=use, xy=xy, z=z, contrast=mean.reshape(len(xy),len(xy),len(z)),
                block_best=block_best, optimum=optimum, offsets=probes, bcat=b, dapi=d)


def direct_comparison(mesh, segments, measured_xyz, valid, delta, near_edges):
    """Repeat the raw closest-triangle test on fixed Bcat-only stage 14 boundaries."""
    import igl
    counts = []
    for shift in (np.zeros(3), delta, -np.asarray(delta)):
        _, _, points = igl.point_mesh_squared_distance(measured_xyz[valid]+shift, mesh.v, mesh.f.astype(np.int64))
        counts.append(int(near_edges(points, segments, limit=.5).sum()))
    return counts

