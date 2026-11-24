"""Physical before/after views of conservative parent-mesh retriangulation."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection


def plot_mesh_repair(vertices, before, after, face_ids, *, title='Mesh repair'):
    """Show the organoid and a fixed-scale closeup, retaining original coordinates."""
    v, before, after = np.asarray(vertices), np.asarray(before), np.asarray(after)
    ids = np.asarray(face_ids, int)
    focus = ids[:1]
    center = v[before[focus]].reshape(-1, 3).mean(axis=0)
    extent = np.ptp(v[before[focus]].reshape(-1, 3), axis=0).max()
    radius = max(extent*1.2, np.linalg.norm(v[before[focus, 0]]-v[before[focus, 1]], axis=1).max()*1.5)
    local = np.linalg.norm(v[before].mean(axis=1)-center, axis=1) < radius*1.2
    fig = plt.figure(figsize=(13, 4.5), layout='constrained')
    global_center = (v.min(axis=0)+v.max(axis=0))/2
    global_radius = np.ptp(v, axis=0).max()*.55
    for j, (label, f, mask, c, r) in enumerate([
        ('Whole organoid', before, np.ones(len(before), bool), global_center, global_radius),
        ('Before · red: flagged face(s)', before, local, center, radius),
        ('After · same vertices and scale', after, local, center, radius),
    ]):
        ax = fig.add_subplot(1, 3, j+1, projection='3d', computed_zorder=False)
        shown = np.flatnonzero(mask)
        colors = np.tile(to_rgba('#97b7c8'), (len(shown), 1))
        colors[np.isin(shown, ids)] = to_rgba('#db6a50')
        mesh = Poly3DCollection(v[f[shown]], facecolors=colors, linewidths=.35 if j else 0, shade=True, zorder=1)
        if j: mesh.set_edgecolor('#555555')
        ax.add_collection3d(mesh)
        if j:
            edges = np.concatenate([f[focus][:, [0, 1]], f[focus][:, [1, 2]], f[focus][:, [2, 0]]])
            ax.add_collection3d(Line3DCollection(v[edges], colors='#b23b23', linewidths=2, zorder=5))
        if j == 0: ax.scatter(*center, color='red', s=22, depthshade=False)
        for axis, x in zip('xyz', c): getattr(ax, 'set_'+axis+'lim')(x-r, x+r)
        ax.set_box_aspect((1, 1, 1)); ax.set_proj_type('ortho'); ax.view_init(25, -60)
        ax.set_title(label, fontsize=10); ax.set_axis_off()
    fig.suptitle(title, fontsize=11)
    return fig
