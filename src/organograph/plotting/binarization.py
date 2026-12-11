"""Plotly inspection of local Bcat binarization on the original surface."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from organograph.plotting.meshes import plot_organoid_mesh
from organograph.plotting.fluorescence import surface_display_limits


SYNC_SURFACE_CAMERAS_JS = """
const graph = document.getElementById('{plot_id}');
let syncing = false;
graph.on('plotly_relayout', function(event) {
    if (syncing) return;
    const source = event['scene.camera'] ? 'scene' : (event['scene2.camera'] ? 'scene2' : null);
    if (!source) return;
    const target = source === 'scene' ? 'scene2' : 'scene';
    syncing = true;
    Plotly.relayout(graph, {[target + '.camera']: event[source + '.camera']})
        .finally(() => { syncing = false; });
});
"""


def plot_surface_binarization(mesh, values, result, *, title="Local Bcat binarization",
                              color_limits=None, fig_size=(1350, 650)):
    """Side-by-side raw mean and binary candidate field on unchanged geometry.

    White=0, black=1, gray=missing/insufficient local support. Stored vertex
    masks are exactly binary; the display uses a step colorscale at 0.5 within
    triangles. Faces with any missing vertex are gray. No mask closing or
    interpolation of missing values is performed. Cameras initially match.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    values, binary, faces = np.asarray(values), np.asarray(result['binary']), np.asarray(mesh.f)
    if color_limits is None:
        color_limits = surface_display_limits(values)
    figure = make_subplots(rows=1, cols=2, specs=[[{'type': 'scene'}, {'type': 'scene'}]],
                           horizontal_spacing=.06,
                           subplot_titles=('Projected mean Bcat', 'Local binary membrane candidates'))
    binary_scale = [[0., '#f7f7f7'], [.499999, '#f7f7f7'], [.5, '#141414'], [1., '#141414']]
    lighting = dict(ambient=1., diffuse=0., specular=0., fresnel=0.)
    coords = dict(x=np.asarray(mesh.v[:, 0], dtype=np.float32),
                   y=np.asarray(mesh.v[:, 1], dtype=np.float32),
                   z=np.asarray(mesh.v[:, 2], dtype=np.float32))
    custom = _binarization_hover(values, result)
    for column, (field, scale, limits) in enumerate(((values, 'Viridis', color_limits),
                                                    (binary, binary_scale, (0., 1.))), start=1):
        valid_faces = np.isfinite(field[faces]).all(axis=1)
        child = SimpleNamespace(v=mesh.v, f=faces[valid_faces])
        base = plot_organoid_mesh(child, np.nan_to_num(field, nan=limits[0]), backend='plotly',
                                  center_at_zero=False, colorscale=scale, vmin=limits[0], vmax=limits[1])
        trace = base.data[0]
        trace.update(**coords, intensity=np.nan_to_num(field, nan=limits[0]).astype(np.float32), lighting=lighting,
                      visible=bool(valid_faces.any()), customdata=custom,
                      hovertemplate=('Mean Bcat: %{customdata[0]:.1f}<br>Local threshold: %{customdata[1]:.1f}'
                                     '<br>Local low: %{customdata[2]:.1f}<br>Local high: %{customdata[3]:.1f}'
                                     '<extra></extra>'))
        trace.colorbar = dict(title='Mean Bcat' if column == 1 else 'Binary',
                              x=.44 if column == 1 else 1.01, thickness=12, len=.8)
        if column == 2:
            trace.colorbar.update(tickvals=[0, 1], ticktext=['0: low', '1: bright'])
        figure.add_trace(trace, row=1, col=column)
        missing = faces[~valid_faces]
        figure.add_trace(go.Mesh3d(**coords, i=missing[:, 0], j=missing[:, 1], k=missing[:, 2],
                                   visible=bool(len(missing)), color='#bdbdbd', lighting=lighting,
                                   showscale=False, hovertemplate='Missing projection or insufficient local support<extra></extra>'),
                          row=1, col=column)
        scene = base.layout.scene.to_plotly_json()
        scene.update(uirevision=title)
        figure.update_layout(**{('scene' if column == 1 else 'scene2'): scene})
    radius, fraction = float(result['radius_um']), float(result['threshold_fraction'])
    figure.update_layout(
        width=fig_size[0], height=fig_size[1], template='plotly_white',
        margin=dict(l=5, r=90, t=115, b=10), uirevision=title,
        title=dict(text=f'{title}<br><sup>{radius:g} µm surface neighborhood · local threshold fraction {fraction:g}'
                        ' · white = 0, black = 1, gray = unknown</sup>', x=.02, font=dict(size=17)),
    )
    return figure


def link_surface_cameras(figure_widget):
    """Keep the two views of a FigureWidget at the same camera pose."""
    updating = False

    def mirror(source, target):
        def changed(layout, camera):
            nonlocal updating
            if updating:
                return
            updating = True
            try:
                target.camera = deepcopy(camera.to_plotly_json())
            finally:
                updating = False
        source.on_change(changed, 'camera')

    mirror(figure_widget.layout.scene, figure_widget.layout.scene2)
    mirror(figure_widget.layout.scene2, figure_widget.layout.scene)


def _binarization_hover(values, result):
    # Hover displays one decimal place; keep its JSON compact and finite-safe.
    # Full precision remains in the source field, thresholds and NPZ exports.
    custom = np.round(np.column_stack([values, result['threshold'],
                                       result['local_low'], result['local_high']]), 1)
    finite = np.isfinite(custom)
    custom = custom.astype(object)
    custom[~finite] = None
    return custom


def surface_binarization_widget(records, *, initial_organoid=None, threshold_fraction=.3,
                                min_relative_contrast=0.):
    """Live threshold controls and linked cameras; return (widget, state).

    Sliders update on release, reusing local statistics and mesh geometry.
    Radius changes are pending until Recompute neighborhood is clicked.
    The optional contrast veto is explicit and off by default. Records contain
    mesh, values and statistics. The applied result/figure in state can be
    exported; state['controls'] exposes the widgets for programmatic use.
    A live kernel is required for these Python callbacks.
    """
    import ipywidgets as widgets
    import plotly.graph_objects as go
    from organograph.projection.binarize import local_surface_statistics, binarize_local_contrast

    names = list(records)
    name = initial_organoid or names[0]
    initial = records[name]
    reference = initial['statistics']
    cache = {(key, float(record['statistics']['radius_um'])): record['statistics']
             for key, record in records.items()}
    selected = widgets.Dropdown(options=names, value=name, description='Organoid:')
    radius = widgets.BoundedFloatText(value=float(reference['radius_um']), min=.5, max=50., step=.5,
                                      description='Radius (µm):')
    slider_style = {'description_width': '130px'}
    fraction = widgets.FloatSlider(value=threshold_fraction, min=0., max=1., step=.01,
                                    continuous_update=False, description='Local threshold:',
                                    readout_format='.2f', style=slider_style,
                                    layout=widgets.Layout(width='470px'))
    contrast_enabled = widgets.Checkbox(value=min_relative_contrast > 0,
                                        description='Suppress low-contrast regions', indent=False)
    contrast = widgets.FloatSlider(value=min_relative_contrast if min_relative_contrast > 0 else .1,
                                    min=0., max=1., step=.01, continuous_update=False,
                                    description='Contrast floor:', readout_format='.2f',
                                    disabled=not contrast_enabled.value, style=slider_style,
                                    layout=widgets.Layout(width='470px'))
    recompute = widgets.Button(description='Recompute neighborhood', button_style='primary',
                                layout=widgets.Layout(width='220px'))
    status = widgets.HTML()
    image_auto_contrast = widgets.Checkbox(value=False, description='Auto contrast image (display only)', indent=False)
    instructions = widgets.HTML(
        '<b>Lower the local threshold to retain weaker signal.</b> '
        'Sliders update when released; rotate either panel to rotate both. '
        'Radius changes require Recompute neighborhood. Run this cell in a live kernel to activate the controls.')
    result = dict(reference, **binarize_local_contrast(initial['values'], reference,
                  threshold_fraction=threshold_fraction, min_relative_contrast=min_relative_contrast))
    def image_limits(record):
        return (surface_display_limits(record['values']) if image_auto_contrast.value
                else record.get('color_limits', surface_display_limits(record['values'])))

    figure = go.FigureWidget(plot_surface_binarization(
        initial['mesh'], initial['values'], result, title=initial.get('display_title', name),
        color_limits=image_limits(initial)))
    link_surface_cameras(figure)
    state = dict(organoid=name, result=result, figure=figure,
                 controls=dict(organoid=selected, radius=radius, threshold=fraction,
                               contrast_enabled=contrast_enabled, contrast=contrast, recompute=recompute,
                               image_auto_contrast=image_auto_contrast))
    busy = False

    def update_status(change=None):
        result = state['result']
        finite = np.isfinite(result['binary'])
        area = result['vertex_area_um2']
        bright = result['binary'] == 1
        foreground = area[bright].sum() / area[finite].sum() if finite.any() else np.nan
        pending = (f" <b>Pending radius {radius.value:g} µm: click Recompute neighborhood.</b>"
                   if radius.value != float(result['radius_um']) else '')
        status.value = (f"Applied: <b>{state['organoid']}</b>, radius {float(result['radius_um']):g} µm, "
                        f"threshold fraction {float(result['threshold_fraction']):.2f}, "
                        f"contrast floor {float(result['min_relative_contrast']):.2f}. "
                        f"Bright: {foreground:.1%} of classified surface area; "
                        f"unknown: {(~finite).mean():.3%} of vertices. "
                        f"Image scale: {figure.data[0].cmin:.1f}–{figure.data[0].cmax:.1f} "
                        f"({'selected-field auto' if image_auto_contrast.value else 'fixed reference'})." + pending)

    def redraw(change=None, *, use_pending_radius=False):
        nonlocal busy
        if busy:
            return
        busy = True
        recompute.disabled = True
        try:
            record = records[selected.value]
            applied_key = (state['organoid'], float(state['result']['radius_um']))
            target_radius = radius.value if use_pending_radius else applied_key[1]
            key = (selected.value, target_radius)
            if key not in cache:
                status.value = 'Computing local surface neighborhoods…'
                cache[key] = local_surface_statistics(
                    record['mesh'], record['values'], radius_um=target_radius,
                    percentiles=reference['percentiles'],
                    min_valid_area_fraction=float(reference['min_valid_area_fraction']),
                    min_valid_vertices=int(reference['min_valid_vertices']),
                )
            statistics = cache[key]
            floor = contrast.value if contrast_enabled.value else 0.
            result = dict(statistics, **binarize_local_contrast(record['values'], statistics,
                          threshold_fraction=fraction.value, min_relative_contrast=floor))
            if key == applied_key:
                # Threshold edits do not change geometry or which values are
                # observed. Send only the changed field and hover information.
                custom = _binarization_hover(record['values'], result)
                with figure.batch_update():
                    figure.data[2].intensity = np.nan_to_num(result['binary'], nan=0.).astype(np.float32)
                    figure.data[0].customdata = custom
                    figure.data[2].customdata = custom
                    figure.layout.title.text = (
                        f"{record.get('display_title', selected.value)}<br><sup>{target_radius:g} µm surface neighborhood · "
                        f"local threshold fraction {fraction.value:g} · white = 0, black = 1, gray = unknown</sup>")
            else:
                replacement = plot_surface_binarization(
                    record['mesh'], record['values'], result, title=record.get('display_title', selected.value),
                    color_limits=image_limits(record))
                camera = figure.layout.scene.camera.to_plotly_json()
                layout = replacement.layout.to_plotly_json()
                layout['scene']['camera'] = deepcopy(camera)
                layout['scene2']['camera'] = deepcopy(camera)
                with figure.batch_update():
                    for trace, new in zip(figure.data, replacement.data):
                        trace.update(new.to_plotly_json())
                    figure.update_layout(layout)
            state.update(organoid=selected.value, result=result)
            update_status()
        except Exception as exc:
            status.value = f'Could not apply settings: {type(exc).__name__}: {exc}'
            raise
        finally:
            busy = False
            recompute.disabled = False

    def toggle_contrast(change):
        contrast.disabled = not contrast_enabled.value
        redraw()

    def update_image_contrast(change):
        low, high = image_limits(records[state['organoid']])
        with figure.batch_update():
            figure.data[0].cmin, figure.data[0].cmax = low, high
        update_status()

    selected.observe(redraw, names='value')
    fraction.observe(redraw, names='value')
    contrast.observe(redraw, names='value')
    contrast_enabled.observe(toggle_contrast, names='value')
    image_auto_contrast.observe(update_image_contrast, names='value')
    radius.observe(update_status, names='value')
    recompute.on_click(lambda button: redraw(use_pending_radius=True))
    update_status()
    view = widgets.VBox([
        instructions, widgets.HBox([selected, radius, recompute]), fraction,
        widgets.HBox([contrast_enabled, contrast]), image_auto_contrast, status, figure,
    ])
    return view, state
