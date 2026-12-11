"""Continuous Bcat gain inspection using the original surface and linked views."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from organograph.plotting.binarization import link_surface_cameras, SYNC_SURFACE_CAMERAS_JS
from organograph.plotting.fluorescence import surface_display_limits
from organograph.plotting.meshes import plot_organoid_mesh


FIELDS = {'equalized': 'Gain-adjusted intensity', 'background': 'Estimated background',
          'gain': 'Applied gain', 'equalized_excess': 'Adjusted intensity − background'}


def _right_field(result, field, intensity_limits):
    values = np.asarray(result[field])
    if field == 'gain':
        lo, hi = map(float, result['gain_limits'])
        if lo == hi:
            lo, hi = .5, 1.5
        middle = (1. - lo) / (hi - lo)
        scale = [[0., '#2166ac'], [middle, '#f7f7f7'], [1., '#b2182b']]
        if lo == 1.:
            scale = [[0., '#f7f7f7'], [1., '#b2182b']]
        elif hi == 1.:
            scale = [[0., '#2166ac'], [1., '#f7f7f7']]
    else:
        lo, hi = intensity_limits if field == 'equalized' else surface_display_limits(values)
        scale = 'Viridis'
    return values, float(lo), float(hi), scale


def _hover(values, result):
    data = np.column_stack([values, result['background'], result['signal_reference'],
                            result['gain'], result['equalized']])
    data = np.round(data, 2)
    finite = np.isfinite(data)
    data = data.astype(object)
    data[~finite] = None
    return data


def _title(title, result):
    return (f"{title}<br><sup>Target signal − background: {float(result['target_contrast']):.1f} · "
            f"strength {float(result['strength']):.0%} · continuous intensity, no binary mask</sup>")


def plot_surface_contrast(mesh, values, result, *, title='Bcat local contrast',
                          field='equalized', color_limits=None, fig_size=(1350, 650)):
    """Raw and adjusted intensity use the SAME color limits and lighting.

    Diagnostic background/excess/gain views use labeled scales appropriate to
    their units. Gray denotes missing data for the selected field; an unknown
    background estimate does not remove a measured value from the adjusted field.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if field not in FIELDS:
        raise ValueError(f'field must be one of {tuple(FIELDS)}')
    values, faces = np.asarray(values), np.asarray(mesh.f)
    limits = color_limits if color_limits is not None else surface_display_limits(values)
    right, lo, hi, scale = _right_field(result, field, limits)
    figure = make_subplots(rows=1, cols=2, specs=[[{'type': 'scene'}, {'type': 'scene'}]],
                           horizontal_spacing=.06,
                           subplot_titles=('Original fixed-band mean', FIELDS[field]))
    coordinates = dict(x=np.asarray(mesh.v[:, 0], dtype=np.float32),
                       y=np.asarray(mesh.v[:, 1], dtype=np.float32),
                       z=np.asarray(mesh.v[:, 2], dtype=np.float32))
    lighting = dict(ambient=1., diffuse=0., specular=0., fresnel=0.)
    custom = _hover(values, result)
    for column, (data, low, high, colorscale, label) in enumerate([
        (values, *limits, 'Viridis', 'Original Bcat'), (right, lo, hi, scale, FIELDS[field]),
    ], start=1):
        valid = np.isfinite(data[faces]).all(axis=1)
        base = plot_organoid_mesh(SimpleNamespace(v=mesh.v, f=faces[valid]),
                                  np.nan_to_num(data, nan=low), backend='plotly', center_at_zero=False,
                                  colorscale=colorscale, vmin=low, vmax=high)
        trace = base.data[0]
        trace.update(**coordinates, intensity=np.nan_to_num(data, nan=low).astype(np.float32),
                      visible=bool(valid.any()), lighting=lighting, customdata=custom,
                      colorbar=dict(title=label, x=.44 if column == 1 else 1.01, thickness=12, len=.8),
                      hovertemplate=('Original: %{customdata[0]:.1f}<br>Background: %{customdata[1]:.1f}'
                                     '<br>Local signal reference: %{customdata[2]:.1f}<br>Gain: %{customdata[3]:.2f}'
                                     '<br>Adjusted: %{customdata[4]:.1f}<extra></extra>'))
        figure.add_trace(trace, row=1, col=column)
        missing = faces[~valid]
        figure.add_trace(go.Mesh3d(**coordinates, i=missing[:, 0], j=missing[:, 1], k=missing[:, 2],
                                   visible=bool(len(missing)), color='lightgray', lighting=lighting,
                                   showscale=False, hovertemplate='Selected field unavailable<extra></extra>'),
                          row=1, col=column)
        scene = base.layout.scene.to_plotly_json()
        scene['uirevision'] = title
        figure.update_layout(**{('scene' if column == 1 else 'scene2'): scene})
    figure.update_layout(width=fig_size[0], height=fig_size[1], template='plotly_white',
                          margin=dict(l=5, r=95, t=115, b=10), uirevision=title,
                          title=dict(text=_title(title, result), x=.02, font=dict(size=17)))
    return figure


def surface_contrast_widget(records, *, target_contrast, initial_organoid=None,
                            strength=1., gain_limits=(.25, 4.)):
    """Live continuous gain controls; return (widget, applied state).

    Records contain mesh, values, statistics and optional original color_limits.
    Strength, gain bounds and target update on release. Neighborhood radius and
    background/high percentile changes apply only on Recompute neighborhood.
    The chosen common target stays fixed when neighborhoods change.
    """
    import ipywidgets as widgets
    import plotly.graph_objects as go
    from organograph.projection.binarize import local_surface_statistics
    from organograph.projection.contrast import equalize_surface_contrast

    name = initial_organoid or next(iter(records))
    initial = records[name]
    reference = initial['statistics']
    cache = {(key, float(r['statistics']['radius_um']), *map(float, r['statistics']['percentiles'])): r['statistics']
             for key, r in records.items()}
    selected = widgets.Dropdown(options=list(records), value=name, description='Organoid:')
    field = widgets.Dropdown(options=[(label, key) for key, label in FIELDS.items()],
                             value='equalized', description='Right view:')
    radius = widgets.BoundedFloatText(value=float(reference['radius_um']), min=.5, max=50., step=.5,
                                      description='Radius (µm):')
    background = widgets.BoundedIntText(value=int(reference['percentiles'][0]), min=0, max=49,
                                        description='Background %:')
    high = widgets.BoundedIntText(value=int(reference['percentiles'][1]), min=51, max=100,
                                  description='Signal %:')
    recompute = widgets.Button(description='Recompute neighborhood', button_style='primary',
                                layout=widgets.Layout(width='220px'))
    slider_options = dict(continuous_update=False, style={'description_width': '130px'},
                          layout=widgets.Layout(width='440px'))
    target = widgets.FloatSlider(value=target_contrast, min=1., max=max(100., target_contrast * 3), step=25.,
                                 description='Target difference:', readout_format='.0f', **slider_options)
    amount = widgets.FloatSlider(value=strength, min=0., max=1., step=.05,
                                 description='Strength:', **slider_options)
    minimum = widgets.FloatSlider(value=gain_limits[0], min=.05, max=1., step=.05,
                                  description='Minimum gain:', **slider_options)
    maximum = widgets.FloatSlider(value=gain_limits[1], min=1., max=max(8., gain_limits[1]), step=.25,
                                  description='Maximum gain:', **slider_options)
    auto = widgets.Checkbox(value=False, description='Shared auto contrast (display only)', indent=False)
    status = widgets.HTML()
    result = dict(reference, **equalize_surface_contrast(initial['values'], reference, target_contrast=target_contrast,
                  strength=strength, gain_limits=gain_limits))

    def display_limits(record, result):
        if auto.value:
            return surface_display_limits(np.r_[record['values'], result['equalized']])
        return record.get('color_limits', surface_display_limits(record['values']))

    figure = go.FigureWidget(plot_surface_contrast(initial['mesh'], initial['values'], result,
                             title=initial.get('display_title', name), color_limits=display_limits(initial, result)))
    link_surface_cameras(figure)
    state = dict(organoid=name, result=result, figure=figure,
                 controls=dict(organoid=selected, field=field, radius=radius, background=background, high=high,
                               recompute=recompute, target=target, strength=amount, minimum_gain=minimum,
                               maximum_gain=maximum, auto_contrast=auto))
    busy = False

    def update_status(change=None):
        p = state['result']
        pending = ((radius.value, background.value, high.value)
                   != (float(p['radius_um']), *map(float, p['percentiles'])))
        area = p['vertex_area_um2']
        observed = np.isfinite(p['equalized'])
        fraction = area[p['gain_limited']].sum() / area[observed].sum() if observed.any() else np.nan
        neutral = area[observed & ~p['correction_eligible']].sum() / area[observed].sum() if observed.any() else np.nan
        status.value = (f"Applied: <b>{state['organoid']}</b>, radius {float(p['radius_um']):g} µm, "
                        f"background percentile {float(p['percentiles'][0]):g}, signal percentile {float(p['percentiles'][1]):g}. "
                        f"Target difference {float(p['target_contrast']):.1f}; gain capped on {fraction:.1%} of observed area; "
                        f"flat/unsupported neighborhoods retain original values on {neutral:.1%}. "
                        'Original and adjusted intensity share one color scale; diagnostic views have labeled scales.'
                        + (' <b>Neighborhood edits pending: click Recompute.</b>' if pending else ''))

    def redraw(change=None, *, use_pending=False):
        nonlocal busy
        if busy:
            return
        busy = True
        recompute.disabled = True
        try:
            old = state['result']
            old_key = (state['organoid'], float(old['radius_um']), *map(float, old['percentiles']))
            params = (radius.value, background.value, high.value) if use_pending else old_key[1:]
            key = (selected.value, *params)
            record = records[selected.value]
            if key not in cache:
                status.value = 'Computing local background and signal reference…'
                cache[key] = local_surface_statistics(record['mesh'], record['values'], radius_um=params[0],
                    percentiles=params[1:], min_valid_area_fraction=float(reference['min_valid_area_fraction']),
                    min_valid_vertices=int(reference['min_valid_vertices']))
            statistics = cache[key]
            p = dict(statistics, **equalize_surface_contrast(record['values'], statistics,
                     target_contrast=target.value, strength=amount.value, gain_limits=(minimum.value, maximum.value)))
            limits = display_limits(record, p)
            title = record.get('display_title', selected.value)
            if selected.value == state['organoid']:
                right, lo, hi, scale = _right_field(p, field.value, limits)
                faces = record['mesh'].f
                valid = np.isfinite(right[faces]).all(axis=1)
                custom = _hover(record['values'], p)
                with figure.batch_update():
                    figure.data[0].cmin, figure.data[0].cmax = limits
                    figure.data[0].customdata = custom
                    figure.data[2].update(intensity=np.nan_to_num(right, nan=lo).astype(np.float32),
                        cmin=lo, cmax=hi, colorscale=scale, customdata=custom,
                        colorbar=dict(title=FIELDS[field.value], x=1.01, thickness=12, len=.8))
                    for trace, mask in zip(figure.data[2:], (valid, ~valid)):
                        f = faces[mask]
                        trace.i, trace.j, trace.k = f[:, 0], f[:, 1], f[:, 2]
                        trace.visible = bool(len(f))
                    figure.layout.annotations[1].text = FIELDS[field.value]
                    figure.layout.title.text = _title(title, p)
            else:
                replacement = plot_surface_contrast(record['mesh'], record['values'], p, field=field.value,
                                                      title=title, color_limits=limits)
                layout = replacement.layout.to_plotly_json()
                camera = figure.layout.scene.camera.to_plotly_json()
                layout['scene']['camera'] = deepcopy(camera)
                layout['scene2']['camera'] = deepcopy(camera)
                with figure.batch_update():
                    for trace, new in zip(figure.data, replacement.data):
                        trace.update(new.to_plotly_json())
                    figure.update_layout(layout)
            state.update(organoid=selected.value, result=p)
            update_status()
        finally:
            busy = False
            recompute.disabled = False

    for control in (selected, field, target, amount, minimum, maximum, auto):
        control.observe(redraw, names='value')
    for control in (radius, background, high):
        control.observe(update_status, names='value')
    recompute.on_click(lambda button: redraw(use_pending=True))
    update_status()
    intro = widgets.HTML('<b>Continuous intensity:</b> background is anchored; gain acts only above it. '
                         'Strength 0 shows the original field. Gain/target controls update on release. '
                         'Neighborhood edits require Recompute. Rotate either panel to rotate both.')
    view = widgets.VBox([intro, widgets.HBox([selected, field]), widgets.HBox([target, amount]),
                         widgets.HBox([minimum, maximum]), widgets.HBox([radius, background, high, recompute]),
                         auto, status, figure])
    return view, state
