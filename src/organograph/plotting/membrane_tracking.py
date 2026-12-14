"""Linked mesh and raw TIFF cross-section views for membrane tracking."""
from io import BytesIO

import numpy as np
from scipy.ndimage import map_coordinates

from .adaptive import _panel, projection_comparison_widget


METHODS = {'normal': 'Straight', 'tracked': 'Tracked'}


def _field(record, mode, field):
    d = record['data']
    lo, hi = record['color_limits']
    if field in ('mean', 'equalized'):
        return d[mode+'_'+field], lo, hi, 'Viridis', 'Intensity'
    if field.startswith('layer_'):
        return d[mode+'_layers'][:, int(field[6:])], lo, hi, 'Viridis', 'Intensity'
    if field == 'difference':
        span = .2*(hi-lo)
        return d[mode+'_mean']-d['normal_mean'], -span, span, 'RdBu_r', 'Δ mean'
    if field == 'start':
        start = d['ridge_start'] if 'ridge_start' in d else np.full(len(d['tracked']), d['edges_um'][0])
        return start, 1., 6., 'Plasma', 'µm'
    if field in ('fallback', 'depth_fallback'):
        fixed = d.get('ridge_fallback', np.zeros(len(d['tracked']), bool))
        value = fixed if field == 'depth_fallback' else (~d['tracked'] & ~fixed & (mode == 'tracked'))
        scale = [[0., '#274967'], [.499, '#274967'], [.5, '#ffb74e'], [1., '#ffb74e']]
        return value.astype(float), 0., 1., scale, 'Fallback'
    if field == 'shift':
        value = np.linalg.norm(d['tangent_offset_xyz_um'][:, -1], axis=1)
        return value if mode == 'tracked' else np.zeros_like(value), 0., 1.5, 'Plasma', 'µm'
    if field == 'tilt':
        value = np.mean(d['tilt_deg'], axis=1)
        return value if mode == 'tracked' else np.zeros_like(value), 0., 50., 'Plasma', '°'
    raise ValueError(field)


def tracking_viewer(records, initial_organoid='day4p5_A06_31', *, ridge_records=None):
    """Compare means or individual slabs, preserving camera and display limits."""
    fields = {'equalized': 'Processed Bcat', 'mean': 'Raw mean', 'difference': 'Change from straight',
              'shift': 'Net lateral shift', 'tilt': 'Mean tilt', 'fallback': 'Straight fallback'}
    edges = records[initial_organoid]['data']['edges_um']
    methods = METHODS
    if ridge_records:
        methods = {'ridge_normal': 'Ridge · straight', 'normal': 'Fixed · straight',
                   'tracked': 'Fixed · tracked', 'ridge_tracked': 'Ridge · tracked'}
        fields.update(start='Starting depth', depth_fallback='Depth fallback', fallback='Tracking fallback')
        edges = edges - edges[0]
    prefix = '+' if ridge_records else ''
    fields.update({f'layer_{k}': f'Layer {k+1} · {prefix}{a:g}–{b:g} µm'
                   for k, (a, b) in enumerate(zip(edges, edges[1:]))})

    def select_record(name, mode):
        return (ridge_records if mode.startswith('ridge_') else records)[name]

    def panel(record, mode, field, side):
        source = select_record(record['name'], mode)
        key = mode.removeprefix('ridge_')
        return _panel(source, key, field, side, methods={key: methods[mode]}, fields=fields,
                      get_field=_field)

    ui, state = projection_comparison_widget(records, initial_organoid, methods=methods,
                                             field_options=fields, panel=panel)
    state['select_record'] = select_record
    return ui, state


def example_vertex(record):
    """Illustrative high-contrast example from the largest 20% of shifts."""
    d = record['data']
    line = np.isfinite(d['membrane_normal_xyz']).all(axis=(1, 2))
    shift = np.linalg.norm(d['tangent_offset_xyz_um'][:, -1], axis=1)
    if not d['tracked'].any():
        return 0
    ids = np.flatnonzero(d['tracked'] & line & (shift >= np.nanpercentile(shift, 80)))
    if not len(ids):
        ids = np.flatnonzero(d['tracked'])
    strength = d['normal_layers'][ids, 0] * np.mean(d['relative_texture'][ids], axis=1)
    return int(ids[strength.argmax()])


def plot_track_section(record, i):
    """Section through the mesh normal and the last valid lateral displacement."""
    from matplotlib.figure import Figure
    data, images = record['data'], record['images']
    anchor = record['mesh'].v[i]
    n = data['normals_xyz'][i]
    offsets = data['tangent_offset_xyz_um'][i]
    adaptive = data['centers_um'].ndim == 2
    centers = data['centers_um'][i] if adaptive else data['centers_um']
    edges = data['edges_um'][i] if adaptive else data['edges_um']
    valid = np.isfinite(offsets).all(axis=1)
    axis = offsets[valid][-1] if valid.any() else np.zeros(3)
    if np.linalg.norm(axis) < 1.e-6:
        axis = np.cross(n, np.eye(3)[np.argmin(abs(n))])
    axis = axis/np.linalg.norm(axis)
    lateral = offsets @ axis
    residual = np.linalg.norm(offsets-lateral[:, None]*axis, axis=1)
    width = max(3., np.max(np.abs(lateral[valid]), initial=0.)+1.)
    depth = edges[-1]+1.
    z, x = np.mgrid[0:depth:200j, -width:width:220j]
    points = anchor + x[..., None]*axis - z[..., None]*n
    coords = ((points-images['origin_xyz'])/np.asarray(images['spacing_zyx'])[::-1])[..., ::-1]
    raw = map_coordinates(images['image'], coords.transpose(2, 0, 1), order=1, output=np.float32,
                          cval=np.nan, prefilter=False)
    fig = Figure(figsize=(10.5, 4.1), layout='constrained')
    section, curves = fig.subplots(1, 2)
    lo, hi = record['color_limits']
    if np.isfinite(raw).any():
        hi = max(hi, np.nanpercentile(raw, 99.7))
    section.imshow(raw, origin='upper', extent=(-width, width, depth, 0),
                   vmin=lo, vmax=hi, cmap='gray', aspect='equal')
    for edge in edges:
        section.axhline(edge, color='white', alpha=.35, lw=.7, ls=':')
    section.plot([0, 0], [0, depth], color='#43c7ff', ls='--', lw=1.6)
    section.plot(lateral, centers, 'o-', color='#ff9346', markeredgecolor='#66361a',
                 markersize=5, lw=1.8)
    section.set(xlabel='Lateral distance (µm)', ylabel='Inward depth (µm)', title='Raw Bcat section')
    for mode, color, marker in [('normal', '#1274a0', 's--'), ('tracked', '#c4531d', 'o-')]:
        curves.plot(centers, data[mode+'_layers'][i], marker, color=color, label=METHODS[mode])
    curves.set(xlabel='Layer center (µm)', ylabel='Mean Bcat intensity', title='Thin layers before gain')
    if len(centers) <= 8:
        curves.set_xticks(centers, [f'{d:.2f}' for d in centers])
    curves.grid(alpha=.2)
    curves.spines[['right', 'top']].set_visible(False)
    curves.legend(frameon=False)
    status = 'Complete track' if data['tracked'][i] else 'Straight fallback'
    if adaptive and data['ridge_fallback'][i]:
        status = 'Depth fallback'
    scheme = 'Ridge' if adaptive else 'Fixed'
    distance = np.max(residual[valid], initial=0.)
    fig.suptitle(f"{record['name']}  ·  Vertex {i}  ·  {scheme} {edges[0]:.2f}–{edges[-1]:.2f} µm"
                 f"  ·  {status}  ·  Max. distance from section {distance:.2f} µm", fontsize=11)
    return fig


def track_inspector(records, comparison):
    """Follow mesh clicks or a typed vertex ID with a raw intensity section."""
    import ipywidgets as w
    organoid = comparison['organoid']
    side = w.ToggleButtons(options=[('Left', 0), ('Right', 1)], value=1, description='Inspect')
    def selected():
        return comparison['select_record'](organoid.value, comparison['modes'][side.value].value)
    comparison['inspected_record'] = selected
    record = selected()
    vertex = w.BoundedIntText(value=example_vertex(record), min=0, max=len(record['mesh'].v)-1,
                              description='Vertex')
    control = w.Button(description='Example membrane')
    picture = w.Image(format='png', layout={'max_width': '100%'})
    summary = w.HTML()

    def update(change=None):
        record = selected()
        if change and change['owner'] is organoid:
            vertex.max = len(record['mesh'].v)-1
            vertex.value = example_vertex(record)
        i = vertex.value
        fig = plot_track_section(record, i)
        with BytesIO() as stream:
            fig.savefig(stream, format='png', dpi=110)
            picture.value = stream.getvalue()
        d = record['data']
        rows = []
        for j, valid in enumerate(d['step_valid'][i]):
            if not valid:
                break
            direction = ', '.join(f'{v:+.3f}' for v in d['direction_inward_xyz'][i, j])
            values = [d[k][i, j] for k in ('tilt_deg', 'correlation', 'reverse_error_um', 'two_axis_support')]
            numbers = ''.join(f'<td>{x:.3f}</td>' for x in values)
            rows.append(f'<tr><th>{j+1} → {j+2}</th><td>{direction}</td>{numbers}</tr>')
        summary.value = ('<table><tr><th>Layers</th><th>Inward unit vector (X, Y, Z)</th><th>Tilt (°)</th>'
                         '<th>Correlation</th><th>Reverse error (µm)</th><th>Two-axis support</th></tr>'
                         + ''.join(rows) + '</table>') if rows else 'No accepted step at this vertex.'

    def click(trace, points, selector):
        if points.point_inds:
            side.value = 0 if trace is comparison['figure'].data[0] else 1
            vertex.value = points.point_inds[0]

    def example(button):
        vertex.value = example_vertex(selected())

    for trace in comparison['figure'].data[::2]:
        trace.on_click(click)
    control.on_click(example)
    for mode in comparison['modes']:
        mode.observe(update, names='value')
    side.observe(update, names='value')
    vertex.observe(update, names='value')
    organoid.observe(update, names='value')
    update()
    return w.VBox([w.HBox([vertex, control]), side, picture, summary]), vertex
