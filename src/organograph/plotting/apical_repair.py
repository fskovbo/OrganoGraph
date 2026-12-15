"""Longitudinal inspection of recovered crypts in the two measured channels."""
import numpy as np
from scipy import ndimage as ndi

from ..mesh.lumen_repair import _box, _path, _start


def _section(source, guide, step):
    """Trace a curved section through the bulb and neck, terminating in the supplied lumen."""
    box = _box(guide, source.shape, 14./step)
    axis = guide-_start(box)
    region = source[box]
    clearance = ndi.distance_transform_edt(region > 0)*step
    # Prefer the center of the distal bulb. Wall distances discourage shortcuts.
    candidates = np.argwhere(region == 2)
    if not len(candidates):
        raise ValueError('No recovered bulb in the selected region')
    gap = np.linalg.norm(candidates-axis[5], axis=1)*step
    start = candidates[(clearance[tuple(candidates.T)] - .25*gap).argmax()]
    bulb = np.zeros_like(clearance, dtype=bool)
    bulb[tuple(start)] = True
    cost = np.where(region > 0, 1.+(4./np.maximum(clearance, step))**2, np.inf)
    route = _path(cost, bulb, (region == 1) & (clearance >= 2.))[::-1].astype(float)
    route = ndi.gaussian_filter1d(route, 1.2/step, axis=0, mode='nearest')
    route = np.vstack([axis[0], axis[1], route])
    arc = np.r_[0., np.linalg.norm(np.diff(route, axis=0), axis=-1).cumsum()]*step
    x = np.arange(0., arc[-1], .2)
    line = np.column_stack([np.interp(x, arc, arr) for arr in route.T])
    line = ndi.gaussian_filter1d(line, 6., axis=0, mode='nearest')
    # Two transverse directions fixed relative to the overall crypt axis.
    direction = line[-1]-line[0]
    direction /= np.linalg.norm(direction)
    u = np.cross(direction, np.eye(3)[np.argmin(abs(direction))])
    u /= np.linalg.norm(u)
    return x, (line+_start(box))*step, (u, np.cross(direction, u))


def plot_crypt_repair(record, sample, crypt_id, *, title=''):
    """Raw Bcat and DAPI along two strips, with pre-smoothing provenance contours."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with np.load(record['folder']/'repair.npz') as data:
        source, step = data['source'], float(data['step_um'])
        guide = (data[f'axis_{crypt_id}']-data['origin_xyz'])[:, ::-1]/step
    x, center, vectors = _section(source, guide, step)
    y = np.arange(-14., 14.01, .2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True, sharey=True)
    colors = ['#ffc054', '#20e4d6', '#ff4b92']
    for j, vector in enumerate(vectors):
        grid = (center[None] + y[:, None, None]*vector).transpose(2, 0, 1)
        classes = ndi.map_coordinates(source, grid/step, order=0)
        coords = grid/np.asarray(record['spacing_zyx'])[:, None, None]
        for ax, channel in zip(axes[:, j], ('bcat', 'dapi')):
            img = ndi.map_coordinates(sample[channel], coords, order=1, output=np.float32)
            ax.imshow(img, extent=[0, x[-1], y[0], y[-1]], origin='lower', cmap='gray',
                      vmin=np.percentile(img, 1.), vmax=np.percentile(img, 99.7), aspect='equal')
            for k, color in enumerate(colors, 1):
                if (classes == k).any():
                    ax.contour(x, y, classes == k, levels=[.5], colors=[color], linewidths=1.)
            ax.tick_params(labelsize=8)
        axes[0,j].set_title(f'Longitudinal view {j+1}', fontsize=10)
        axes[1,j].set_xlabel('Distance along section (µm)')
    axes[0,0].set_ylabel('Bcat   ·   offset (µm)')
    axes[1,0].set_ylabel('DAPI   ·   offset (µm)')
    fig.suptitle(f'{title}   ·   crypt {crypt_id}', fontsize=15, weight='bold')
    fig.legend([Line2D([], [], color=c, lw=3) for c in colors], ['Supplied', 'Image-derived', 'Tube'],
               loc='upper center', bbox_to_anchor=(.5,.945), ncol=3, frameon=False)
    fig.subplots_adjust(left=.07, right=.985, bottom=.1, top=.83, hspace=.1, wspace=.06)
    return fig
