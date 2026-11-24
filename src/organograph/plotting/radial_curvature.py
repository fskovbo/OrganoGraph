"""Inspection figures for curvature of continuous radial crypt surfaces."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def plot_curvature_convergence(mesh, quadrature):
    """Discrete-mesh agreement and quadrature-loss convergence; return a figure."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for j, field in enumerate(['mean', 'gaussian']):
        for i, (sample, frame) in enumerate(mesh[mesh.field.eq(field)].groupby('sample_id', sort=False)):
            frame = frame.sort_values('rings')
            axes[0, j].loglog(frame.rings, frame.relative_rms*100, 'o-', label=f'Case {i+1}')
            q = quadrature[quadrature.sample_id.eq(sample)].sort_values('rings')
            values = q[field+'_loss'].to_numpy()
            error = np.abs(values[:-1]/values[-1]-1)*100
            axes[1, j].loglog(q.rings.iloc[:-1], error, 'o-', label=f'Case {i+1}')
        axes[0, j].set(title=f'{field.capitalize()} curvature: discrete vs analytic', ylabel='Relative RMS difference (%)')
        axes[1, j].set(title=f'{field.capitalize()} curvature loss: quadrature', ylabel='Difference from 96 rings (%)')
    for ax in axes.flat:
        ax.set_xlabel('Number of rings (sectors = 4 × rings)')
        ax.grid(True, which='both', alpha=.2)
    axes[0, 0].legend(fontsize=8)
    return fig


def plot_curvature_pole_audit(table):
    """Directional spread approaching the reference pole, with smooth control."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    real_case = 0
    for sample, frame in table.groupby('sample_id', sort=False):
        synthetic = sample.startswith('synthetic_')
        if synthetic:
            label = sample.replace('synthetic_', '').replace('_', ' ') + ' control'
        else:
            real_case += 1
            label = f'Case {real_case}'
        frame = frame.sort_values('theta')
        for ax, name in zip(axes, ['mean_spread', 'gaussian_spread']):
            ax.loglog(frame.theta, frame[name], 'o--' if synthetic else 'o-', label=label)
    for ax, title in zip(axes, ['Mean curvature', 'Gaussian curvature']):
        ax.set(title=title, xlabel='Reference polar angle θ (radians)', ylabel='Max − min around angle (size-scaled)')
        ax.grid(True, which='both', alpha=.2)
    axes[0].legend(fontsize=8)
    return fig


def plot_radial_curvature_fields(fields, n_rings, n_sectors, labels=None):
    """Plot H/K on the interior quadrature grid, leaving pole/rim unsampled.

    `fields` is a RadialCurvature output, converted to NumPy arrays with a batch
    dimension. Quad colors average the four node values; colorbars use each
    sample's complete node range. Physical geometry/curvature are not rescaled.
    """
    vertices = np.asarray(fields['vertices'])
    if vertices.ndim != 3 or vertices.shape[1:] != (n_rings*n_sectors, 3):
        raise ValueError('Expected batched vertices on the specified quadrature grid')
    labels = labels or [f'Crypt {i+1}' for i in range(len(vertices))]
    index = np.arange(n_rings*n_sectors).reshape(n_rings, n_sectors)
    quads = np.stack([index[:-1], np.roll(index[:-1], -1, 1),
                      np.roll(index[1:], -1, 1), index[1:]], -1).reshape(-1, 4)
    fig = plt.figure(figsize=(11, 4*len(vertices)), layout='constrained')
    for i, v in enumerate(vertices):
        center = (v.max(0)+v.min(0))/2
        radius = np.ptp(v, axis=0).max()/2*1.08
        for j, (name, unit) in enumerate([('mean', 'length⁻¹'), ('gaussian', 'length⁻²')]):
            values = np.asarray(fields[name])[i]
            low, high = float(values.min()), float(values.max())
            if low == high:
                low, high = low-1e-8, high+1e-8
            norm = TwoSlopeNorm(0, low, high) if low < 0 < high else Normalize(low, high)
            cmap = plt.get_cmap('coolwarm')
            ax = fig.add_subplot(len(vertices), 2, 2*i+j+1, projection='3d')
            collection = Poly3DCollection(v[quads], facecolors=cmap(norm(values[quads].mean(-1))),
                                         edgecolor='none', rasterized=True)
            ax.add_collection3d(collection)
            ax.set(xlim=(center[0]-radius, center[0]+radius), ylim=(center[1]-radius, center[1]+radius),
                   zlim=(center[2]-radius, center[2]+radius), title=f'{labels[i]} — {name}',
                   xlabel='x', ylabel='y', zlabel='z')
            ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=20, azim=-55)
            fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=.65, label=unit)
    return fig
