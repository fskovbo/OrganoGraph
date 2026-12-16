"""Raw longitudinal Bcat sections along individual nucleus projections."""
import numpy as np
from scipy import ndimage as ndi

from ..projection.membrane_tracking import _basis


def plot_path_sections(record, index, *, method='tracked', angle=0., reference='closest'):
    """Show the original and selected routes at equal physical and intensity scales."""
    results = record['nucleus_paths']
    rows = (results[reference], results[method])
    paths = [r['path'][index, :r['steps'][index]+1] for r in rows]
    labels = ['Closest point' if reference == 'closest' else 'Notebook 23', method.replace('_',' ').capitalize()]
    shift = np.linalg.norm(paths[1][-1]-paths[0][-1])
    title = f"{record['cell_id'][index]}    ·    Endpoint shift {shift:.1f} µm"
    return raw_sections(record, paths, labels, ['#5de3f7', '#ff9075'], title, angle)


def raw_sections(record, paths, labels, colors, heading, angle):
    """Two curved sections from a common origin, sharing transverse axis and scale."""
    import matplotlib.pyplot as plt
    import tifffile

    src = record['source']
    volume, mask = (tifffile.memmap(src[k], mode='r') for k in ('bcat', 'labels'))
    start = paths[0][0]
    axis = paths[0][-1]-start
    if np.linalg.norm(axis) < 1.e-6:
        axis = np.array([0.,0.,1.])
    axis /= np.linalg.norm(axis)
    lateral = paths[1][-1]-start
    lateral -= axis * (axis @ lateral)
    if np.linalg.norm(lateral) < .1:
        lateral = _basis(axis[None])[0, 0]
    lateral /= np.linalg.norm(lateral)
    theta = np.deg2rad(angle)
    lateral = np.cos(theta)*lateral + np.sin(theta)*np.cross(axis, lateral)
    # Both cuts have the same transverse direction. Follow the actual 3D
    # centreline at each arc coordinate, extending slightly past both ends.
    lengths = [np.linalg.norm(np.diff(a, axis=0), axis=1).sum() for a in paths]
    x = np.arange(-2., max(lengths)+2.1, .12)
    y = np.linspace(-5., 5., 101)
    sections = []
    for path in paths:
        s = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
        center = np.column_stack([np.interp(x, s, a) for a in path.T])
        for offset, segment in [(x.clip(max=0), path[1]-start),
                                ((x-s[-1]).clip(min=0), path[-1]-path[-2])]:
            center += offset[:, None]*segment/np.maximum(np.linalg.norm(segment), 1.e-8)
        xyz = center[None]+y[:, None, None]*lateral
        grid = ((xyz-record['origin_xyz'])/record['spacing_zyx'][::-1])[..., ::-1].transpose(2, 0, 1)
        raw = ndi.map_coordinates(volume, grid, order=1, output=float, cval=np.nan)
        tissue = ndi.map_coordinates(mask, grid, order=0) == src['label_id']
        sections.append((s[-1], raw, tissue))

    values = np.concatenate([a[b] for _, a, b in sections])
    if not len(values):
        values = np.concatenate([a.ravel() for _, a, _ in sections])
    low, high = np.nanpercentile(values, [3, 99])
    fig, axes = plt.subplots(2, 1, figsize=(9., 6.), sharex=True, layout='constrained')
    for ax, title, color, (length, raw, tissue) in zip(axes, labels, colors, sections):
        ax.pcolormesh(x, y, raw, shading='nearest', cmap='gray', vmin=low, vmax=high, rasterized=True)
        if tissue.any() and not tissue.all():
            ax.contour(x, y, tissue, levels=[.5], colors='#ffc648', linewidths=.9)
        ax.plot([0, length], [0, 0], '--', lw=1.2, color=color)
        ax.scatter([0], [0], color='white', s=36, edgecolor='black', linewidth=.7, zorder=3)
        ax.scatter([length], [0], marker='D', s=47, color=color, edgecolor='black', linewidth=.6, zorder=3)
        ax.set_title(f'{title}   ·   {length:.1f} µm', loc='left', fontsize=11)
        ax.set_ylabel('Offset (µm)')
    axes[-1].set_xlabel('Distance along each path (µm)')
    fig.suptitle(heading, fontsize=13)
    return fig


def path_section_widget(records, controls, *, reference='closest', default='tracked'):
    """Link the raw sections to the active sample and to clicks on nucleus markers."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display

    def ids(name):
        return [s.split('_')[-1] for s in records[name]['cell_id']]

    def example(name):
        r = records[name]['nucleus_paths'][default]
        group = r['neck'] if r['neck'].any() else np.ones(len(r['neck']), bool)
        candidates = np.flatnonzero(group & ~r['review'])
        if not len(candidates):
            candidates = np.arange(len(group))
        ref = records[name]['nucleus_paths'][reference]
        shift = np.linalg.norm(r['xyz'][candidates]-ref['xyz'][candidates], axis=1)
        return ids(name)[candidates[np.argmin(abs(shift-np.percentile(shift, 90)))]]

    sample = controls['name']
    initial = controls['focus'].value.strip().split('_')[-1] or example(sample.value)
    cell = w.Combobox(value=initial, options=ids(sample.value), description='Cell ID',
                      continuous_update=False, layout={'width':'220px'})
    angle = w.IntSlider(value=0, min=0, max=180, step=15, description='Angle (°)', continuous_update=False)
    isolate = w.Checkbox(value=False, description='Isolate on mesh', indent=False)
    out = w.Output()

    def draw(change=None):
        record = records[sample.value]
        item = cell.value.strip().split('_')[-1]
        if isolate.value:
            controls['focus'].value = item
        method = controls['projection'].value
        if method == reference:
            method = default
        with out:
            out.clear_output(wait=True)
            keys = ids(sample.value)
            if item not in keys:
                print('Choose a nucleus in the selected organoid.')
                return
            i = keys.index(item)
            fig = plot_path_sections(record, i, method=method, angle=angle.value, reference=reference)
            display(fig)
            plt.close(fig)

    def switch(change):
        cell.options = ids(sample.value)
        cell.value = example(sample.value)

    def click(trace, points, state):
        if points.point_inds:
            cell.value = trace.text[points.point_inds[0]].split('_')[-1]

    def focus(change):
        controls['focus'].value = cell.value if isolate.value else ''

    def follow_id(change):
        if change['new'].strip():
            cell.value = change['new'].strip().split('_')[-1]

    controls['focus'].observe(follow_id, names='value')
    controls['figure'].data[2].on_click(click)
    sample.observe(switch, names='value')
    isolate.observe(focus, names='value')
    for control in (cell, angle, controls['projection']):
        control.observe(draw, names='value')
    draw()
    return w.VBox([w.HBox([cell, angle, isolate], layout={'flex_flow':'row wrap'}), out])

