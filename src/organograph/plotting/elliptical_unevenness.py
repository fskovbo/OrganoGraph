"""Plots for the ellipse-deviation validation notebook."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.ticker import NullLocator

from organograph.crypt_morphology.unevenness_study import synthetic_mesh


def _surface(ax, vertices, faces, boundary):
    tri = vertices[faces]
    normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-20)
    shade = .6 + .35*np.abs(normals @ np.array([.3, -.4, .8]))
    colors = shade[:, None]*np.array([.46, .73, .9])
    ax.add_collection3d(Poly3DCollection(tri, facecolors=colors, edgecolors='none', antialiased=False))
    rim = vertices[np.r_[boundary, boundary[0]]]
    ax.plot(*rim.T, color='darkred', lw=1)
    center = (vertices.max(0)+vertices.min(0))/2
    radius = max(vertices.max(0)-vertices.min(0))*.54
    ax.set(xlim=(center[0]-radius, center[0]+radius), ylim=(center[1]-radius, center[1]+radius),
           zlim=(center[2]-radius, center[2]+radius))
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=18, azim=-65)
    ax.set_axis_off()


def plot_control_meshes(output):
    cases = [('elliptical', 'elliptical', 0., 3), ('necked', 'necked', 0., 3),
             ('sheared_bend', 'sheared_bend', 0., 3), ('swept_bend_0.9', 'swept_bend', .9, 3),
             ('axial_ripples', 'axial_ripples', 0., 3), ('lobes_3_amplitude_0.10', 'lobed', .1, 3),
             ('lobes_3_amplitude_0.20', 'lobed', .2, 3), ('lobes_5_amplitude_0.20', 'lobed', .2, 5)]
    names = ['Elliptical', 'Necked bud', 'Sheared bend', 'Swept bend (52°)',
             'Axial ripples', '3 lobes, A=0.10', '3 lobes, A=0.20', '5 lobes, A=0.20']
    scores = pd.read_csv(Path(output)/'synthetics.csv').query('rings == 48').set_index('case')
    fig = plt.figure(figsize=(13, 6), layout='constrained')
    for i, ((key, kind, amplitude, lobes), title) in enumerate(zip(cases, names)):
        v, f, b = synthetic_mesh(kind, rings=32, sectors=128, amplitude=amplitude, lobes=lobes)
        ax = fig.add_subplot(2, 4, i+1, projection='3d')
        _surface(ax, v, f, b)
        ax.set_title(f'{title}\nScore {100*scores.loc[key, "elliptical_unevenness"]:.3f}%', fontsize=10)
    return fig


def plot_synthetic_checks(output):
    d = pd.read_csv(Path(output)/'synthetics.csv')
    normals = pd.read_csv(Path(output)/'known_normal_controls.csv')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')
    for m in [3, 5]:
        g = d[d.kind.eq('lobed') & d.lobes.eq(m) & d.rings.eq(96)].sort_values('amplitude')
        axes[0].plot(100*g.amplitude, 100*g.elliptical_unevenness, '-o', label=f'{m} lobes')
    axes[0].set(xlabel='Peak applied radial modulation (%)', ylabel='Unevenness score (%)', title='Response to added lobes')
    axes[0].legend()
    for case, label in [('hemisphere', 'Hemisphere'), ('elliptical', 'Ellipse'), ('sheared_bend', 'Sheared bend'), ('lobes_3_amplitude_0.10', '3 lobes, A=0.10')]:
        g = d[d.case.eq(case)].sort_values('rings')
        axes[1].loglog(g.sectors, 100*g.elliptical_unevenness, '-o', label=label)
    axes[1].set(xlabel='Sectors (rings = sectors / 4)', ylabel='Unevenness score (%)', title='Polygonal error decreases with resolution')
    axes[1].set_xticks([48, 96, 192, 384], [48, 96, 192, 384])
    axes[1].xaxis.set_minor_locator(NullLocator())
    axes[1].legend(fontsize=8)
    g = d[d.kind.eq('swept_bend') & d.rings.eq(96)].sort_values('amplitude')
    truth = normals[normals.rings.eq(96)].sort_values('amplitude')
    axes[2].plot(np.degrees(g.amplitude), 100*g.elliptical_unevenness, '-o', label='Opening-parallel sections')
    axes[2].plot(np.degrees(truth.amplitude), 100*truth.known_normal_score, '-o', label='Known normal sections (control only)')
    axes[2].set(xlabel='Centerline bend angle (degrees)', ylabel='Unevenness score (%)', title='Small nonzero bias from oblique cuts')
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    return fig


def plot_real_resolution(output):
    d = pd.read_csv(Path(output)/'measurements.csv')
    w = d.pivot(index='sample_id', columns='rings', values='elliptical_unevenness')
    paired = w[[24, 48]].dropna()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
    axes[0].scatter(100*paired[24], 100*paired[48], s=6, alpha=.45)
    lim = 100*paired.to_numpy().max()*1.03
    axes[0].plot([0, lim], [0, lim], 'k--', lw=1)
    axes[0].set(xlabel='24×96 score (%)', ylabel='48×192 score (%)', title=f'{len(paired):,} matched real crypts')
    delta = 100*(paired[48]-paired[24]).abs()
    axes[1].hist(delta, bins=50)
    axes[1].set(xlabel='Absolute score change (percentage points)', ylabel='Crypts', title='Resolution change, not biological difference', yscale='log')
    triples = w[[24, 48, 96]].dropna()
    a, b = 100*(triples[48]-triples[24]).abs(), 100*(triples[96]-triples[48]).abs()
    axes[2].scatter(a, b, s=15)
    low = max(min(a.min(), b.min())*.7, 1e-8)
    high = max(a.max(), b.max())*1.3
    axes[2].plot([low, high], [low, high], 'k--', lw=1)
    axes[2].set(xscale='log', yscale='log', xlim=(low, high), ylim=(low, high),
                xlabel='|48×192 − 24×96| (percentage points)', ylabel='|96×384 − 48×192| (percentage points)',
                title=f'{len(triples)} predetermined cases; below line improves')
    for ax in axes:
        ax.grid(alpha=.2)
    return fig


def plot_real_examples(output):
    files = sorted(Path(output).glob('example_*.npz'))
    fig = plt.figure(figsize=(3.6*len(files), 9), layout='constrained')
    for i, path in enumerate(files):
        with np.load(path) as z:
            ax = fig.add_subplot(3, len(files), i+1, projection='3d')
            _surface(ax, z['vertices'], z['faces'], z['boundary'])
            ax.set_title(f'{str(z["sample_id"]).split("/")[1]}\n{str(z["sample_id"]).split("/")[2]}, score {100*float(z["score"]):.2f}%', fontsize=10)
            n = sum(key.startswith('contour_') for key in z.files)
            indices = np.argsort([abs(float(z[f's_{j}'])-.5) for j in range(n)])
            j = int(indices[0])
            contour, ellipse = z[f'contour_{j}'], z[f'ellipse_{j}']
            ax = fig.add_subplot(3, len(files), len(files)+i+1)
            ax.plot(*np.vstack([contour, contour[0]]).T, label='Section')
            ax.plot(*ellipse.T, '--', label='Moment ellipse')
            ax.set_aspect('equal', adjustable='datalim')
            ax.set(title=f's={float(z[f"s_{j}"]):.1f}, section score {100*float(z[f"score_{j}"]):.2f}%', xlabel='Section coordinate (mesh units)')
            if i == 0:
                ax.legend(fontsize=8)
            ax = fig.add_subplot(3, len(files), 2*len(files)+i+1)
            ax.plot([float(z[f's_{j}']) for j in range(n)], [100*float(z[f'score_{j}']) for j in range(n)], '-o', ms=3)
            ax.set(xlabel='s: 0 deep, 1 opening', ylabel='Section score (%)', xlim=(0, 1))
            ax.grid(alpha=.2)
    return fig


def plot_selected_correlations(output):
    d = pd.read_csv(Path(output)/'selected_spearman.csv', index_col=0)
    labels = ['Elongation', 'Global flatness', 'Hemisphere compactness', 'Transverse RMS size',
              'Opening aspect ratio', 'Body / opening radius', 'Widest position',
              'Lateral offset', 'Centroid bending', 'Elliptical unevenness']
    fig, ax = plt.subplots(figsize=(9, 8), layout='constrained')
    im = ax.imshow(d, vmin=-1, vmax=1, cmap='coolwarm')
    for i, j in np.ndindex(d.shape):
        value = d.iloc[i, j]
        ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=8, color='white' if abs(value)>.65 else 'black')
    ax.set(xticks=range(10), xticklabels=labels, yticks=range(10), yticklabels=labels,
           title='Selected nine measures plus candidate unevenness')
    plt.setp(ax.get_xticklabels(), rotation=50, ha='right')
    fig.colorbar(im, ax=ax, shrink=.8, label='Spearman ρ on common complete measurements')
    return fig


def save_figures(output):
    output = Path(output)
    folder = output/'figures'
    folder.mkdir(exist_ok=True)
    for name, function in [('controls', plot_control_meshes), ('synthetic_checks', plot_synthetic_checks),
                           ('resolution', plot_real_resolution), ('examples', plot_real_examples),
                           ('correlations', plot_selected_correlations)]:
        fig = function(output)
        fig.savefig(folder/f'{name}.png', dpi=140, bbox_inches='tight')
        plt.close(fig)
