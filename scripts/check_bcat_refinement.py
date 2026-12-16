"""Controlled Bcat image tests with known 3D ridge motion and a displaced lumen."""
from types import SimpleNamespace

import igl
import numpy as np
import pandas as pd

from organograph.mesh import apical_alignment as align
from organograph.projection import apical_refinement as refine, lateral_surface as surf


def wall(slope, bend, gap=False):
    """Tilted parallel walls with fixed transverse junctions and a dim interval."""
    z, y, x = np.indices((49, 112, 112), dtype=np.float32)*.25
    def displacement(t):
        return slope*t + bend*np.sin(np.pi*t/6.)
    def ridge(u):
        return np.exp(-.5*((u+2.5) % 5.-2.5)**2/.42**2)
    membrane = np.maximum(ridge(x-displacement(z-2.)), ridge(y))
    if gap:
        membrane[(z >= 5.) & (z <= 6.5)] *= .01
    noise = np.random.default_rng(42).normal(0., 35., z.shape)
    image = (1000.+2400.*membrane+noise).astype(np.uint16)
    vol = dict(image=image, labels=np.ones_like(image, np.uint8), label_id=1,
               spacing_zyx=np.full(3, .25), origin_xyz=np.zeros(3))
    v, f = igl.triangulated_grid(35, 35)
    xyz = np.column_stack((4.+17.*v, np.full(len(v), 2.)))
    s = surf.subdivide(dict(sample_xyz=xyz, sample_faces=f, normals_xyz=np.tile([0.,0.,1.], (len(v),1))))
    depth = np.arange(33)*.25
    # Deliberately underestimate tilt and omit the bulge in the initial field.
    direction = np.array([.62*slope, 0., 1.])
    positions = s.v[:, None]+depth[None, :, None]*direction/np.linalg.norm(direction)
    raw = refine._resample(vol, positions)
    points = positions[:, ::2].astype(np.float32)
    along = (ridge(s.v[:, 0]) > .99) & (ridge(s.v[:, 1]) < .02)
    return s, vol, raw, points, along, displacement


def benchmark():
    rows = []
    for case, args in [('straight', (0.,0.)), ('tilt', (.22,0.)), ('bulge', (0.,.52)),
                       ('dim interval', (0.,.52,True))]:
        s, vol, raw, points, mask, truth = wall(*args)
        _, joint = refine.joint_tracks(s, vol, raw, points, raw[:, 8])
        for method, paths in [('initial', points), ('joint', joint)]:
            depth = paths[mask, :, 2]-2.
            error = paths[mask, :, 0] - s.v[mask, 0, None] - truth(depth)
            rmse = lambda x: float(np.sqrt(np.mean(x**2)))
            rows.append(dict(case=case, method=method, rmse_um=rmse(error[:, :13]),
                             middle_um=rmse(error[(depth >= 3.) & (depth <= 4.5)])))
    return pd.DataFrame(rows)


def lumen(*, flat=False, debris=True):
    """Known spherical sheet with a smooth boundary error and a lumen speck."""
    from scipy.spatial import ConvexHull
    from organograph.mesh.curvature_mean import vertex_normals
    axis = np.r_[np.eye(3), -np.eye(3)]
    f = ConvexHull(axis).simplices.copy()
    a, b, c = axis[f].transpose(1, 0, 2)
    flip = np.sum(a*np.cross(b,c), axis=1) < 0
    f[flip] = f[flip, ::-1]
    for _ in range(3):
        axis, f = igl.upsample(axis, f, 1)
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    shift = .48*axis[:, 0]
    v = (9.+shift[:, None])*axis
    points, faces = igl.upsample(v, f, 1)
    source = np.ones(len(points), np.uint8)
    source[points[:, 2] > 8.6] = 3
    rec = dict(vertices=v, faces=f, sample_xyz=points, sample_faces=faces, provenance=source,
               normals_xyz=vertex_normals(SimpleNamespace(v=points,f=faces),outward=False))
    z, y, x = np.indices((81,81,81), dtype=np.float32)*.4-16.
    radius = np.sqrt(x*x+y*y+z*z)
    image = 900.+3600*np.exp(-.5*((radius-10.)/.55)**2)
    if debris:
        image[(x-7.9)**2+y*y+z*z < .45**2] = 50000.
    if flat:
        image.fill(1000.)
    vol = dict(image=image, spacing_zyx=np.full(3,.4), origin_xyz=np.full(3,-16.))
    return rec, vol, (axis*14., f)


def sphere_check():
    rec, vol, basal = lumen()
    mesh, info = align.align(rec, vol, basal)
    def error(v):
        return np.mean(abs(np.linalg.norm(v, axis=1)-9.))
    return dict(before_um=error(rec['vertices']), after_um=error(mesh['vertices']),
                max_shift_um=max(abs(info['shift'])), min_area_ratio=info['min_area_ratio'])


def bridge_check():
    """Compare a full known bend with and without the central image forces."""
    from organograph.projection import membrane_sheets as sheets
    rows = []
    for gap in (False, True):
        _, vol, _, pts, ridge, truth = wall(0., .52, gap)
        x = pts[ridge, :13]
        field = dict(cycle_error_um=np.zeros(len(x)), cycle_steps=np.full(len(x), 12),
                     cycle_forward=x, cycle_backward=x[:, ::-1])
        for method in ('initial', 'fitted', 'hidden'):
            paths = sheets.fit(vol, field, refine.Parameters(), hide_middle=method == 'hidden')
            y = paths['initial' if method == 'initial' else 'fitted']
            error = y[..., 0]-y[:, 0:1, 0]-truth(y[..., 2]-2.)
            rows.append(dict(dim=gap, method=method, rmse_um=np.sqrt(np.mean(error**2)),
                             center_um=np.sqrt(np.mean(error[:, 16]**2))))
    return pd.DataFrame(rows)

