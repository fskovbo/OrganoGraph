"""Visual checks of the lumen mesh, apical Bcat and nucleus projections."""
from types import SimpleNamespace

import numpy as np

from .bcat_fitting import plot_bcat_nuclei_alignment
from .fluorescence import surface_display_limits
from ..projection.apical import apical_band


def _selection(record, mode, limit):
    if 'nucleus_paths' in record:
        # Keep the same set of cells visible when switching paths.
        r = record['nucleus_paths']['tracked']
        return {'all': np.ones_like(r['neck']), 'off': np.zeros_like(r['neck']),
                'near': ~r['review'], 'review': r['review'], 'neck': r['neck'],
                'neck_review': r['neck'] & r['review'], 'move': r['shift_um'] >= 5.,
                'tie': r['tie_changed'], 'ambiguous': r['ambiguous'], 'close': r['gap_um'] < 1.,
                'before': record['nucleus_paths']['closest']['gap_um'] < 1.}[mode]
    flagged = (record['distance_um'] > limit) | record['inside_lumen']
    return {'near': ~flagged, 'review': flagged, 'all': np.ones_like(flagged),
            'off': np.zeros_like(flagged)}[mode]


def _markers(record, use, xyz, faces):
    # Offset only the WebGL markers. Endpoints and distances stay exact.
    a, b, c = record['vertices'][record['faces'][faces[use]]].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    return xyz[use] + .4*normals/np.linalg.norm(normals, axis=1, keepdims=True)


def plot_apical(record, *, field='equalized', band=None, nuclei='near', limit=30.,
                size=4., paths=False, native=False, fixed_limits=False,
                projection=None, compare=False, use=None, reference='closest'):
    """Use notebook 07's continuous intensity renderer and independent point colors."""
    import plotly.graph_objects as go

    band = record if band is None else band
    v, f = ((record['vertices'], record['faces']) if native else
            (record['sample_xyz'], record['sample_faces']))
    values = band[field][:len(v)]
    title = {'mean': 'Mean Bcat', 'equalized': 'Processed Bcat'}[field]
    lo, hi = surface_display_limits(record['mean'] if fixed_limits else values)
    fig = plot_bcat_nuclei_alignment(SimpleNamespace(v=v, f=f), values, np.array([], int), [],
                                    color_limits=(lo, hi))
    fig.data[0].update(name=title, colorbar_title=title, showscale=True,
                       hovertemplate=title+'  %{intensity:.1f}<extra></extra>')
    if use is None:
        use = _selection(record, nuclei, limit)
    route = record['nucleus_paths'][projection] if projection else None
    pos = route['xyz'] if route else record['projected_xyz']
    xyz = pos[use]
    dots = _markers(record, use, pos, route['face'] if route else record['face'])
    distances = (route or record)['distance_um'][use]
    ids = record['cell_id'][use]
    labels = np.where(record['inside_lumen'][use], 'Inside lumen',
                      np.where(distances > limit, 'Long projection', ''))
    marker = dict(size=size, color=distances, cmin=0., cmax=limit, colorscale='YlOrRd',
                  line=dict(width=.65, color='#261427'), showscale=True,
                  colorbar=dict(title='Distance (µm)', x=1.01, y=.25, len=.44, thickness=15))
    fig.add_trace(go.Scatter3d(x=dots[:, 0], y=dots[:, 1], z=dots[:, 2], mode='markers',
        marker=marker, name='Nuclei', showlegend=False, visible=bool(len(xyz)),
        text=ids, customdata=labels,
        hovertemplate='%{text}<br>%{marker.color:.2f} µm<br>%{customdata}<extra></extra>'))
    if route:
        tip = []
        for i in np.flatnonzero(use):
            flags = [route['reason'][i]] if route['reason'][i] != 'hit' else []
            if record['inside_lumen'][i]:
                flags.append('inside lumen')
            if route['provenance'][i] == 3:
                flags.append('inferred tube')
            if route['gap_um'][i] < 1.:
                flags.append('close pair')
            if 'ambiguous' in route and route['ambiguous'][i]:
                flags.append('ambiguous')
            if 'tie_changed' in route and route['tie_changed'][i]:
                flags.append('tie-break')
            if 'flow_support' in route and projection != 'geometry' and route['flow_support'][i] < .35:
                flags.append('weak flow')
            if route['shift_um'][i] > 8. or route['length_um'][i] > 30.:
                flags.append('long shift or path')
            if not np.isfinite(route['surface_bcat'][i]):
                flags.append('missing Bcat')
            tip.append(f"Path {route['length_um'][i]:.2f} µm · Shift {route['shift_um'][i]:.2f} µm"
                       f"<br>Nearest nucleus on mesh {route['gap_um'][i]:.2f} µm<br>" + ' · '.join(flags))
        fig.data[2].update(customdata=tip)
    if route and paths:
        path = route['path'][use]
        valid = np.isfinite(path[:, :, 0])
        keep = np.column_stack((valid, np.zeros(len(path), bool)))
        keep[:, 1:] |= valid  # one separator after the last sample of every path
        lines = np.pad(path, ((0, 0), (0, 1), (0, 0)), constant_values=np.nan)[keep]
        sizes = np.where(np.nonzero(keep)[1] == 0, 2., 0.)
        names = np.repeat(ids, keep.sum(axis=1))
    else:
        lines = np.stack((record['nuclei_xyz'][use], xyz, np.full_like(xyz, np.nan)), axis=1).reshape(-1, 3)
        sizes, names = np.tile([2., 0., 0.], len(xyz)), np.repeat(ids, 3)
    fig.add_trace(go.Scatter3d(x=lines[:, 0], y=lines[:, 1], z=lines[:, 2], mode='lines+markers',
        visible=bool(paths and len(xyz)), showlegend=False, line=dict(color='#c35572', width=2),
        marker=dict(color='#b82048', size=sizes), text=names,
        hovertemplate='%{text}<extra></extra>', name='Projection paths'))
    if route:
        original = record['nucleus_paths'][reference]
        raw = _markers(record, use, original['xyz'], original['face'])
        label = 'Closest' if reference == 'closest' else 'Notebook 23'
        links = np.stack((raw, dots, np.full_like(dots, np.nan)), axis=1).reshape(-1, 3)
        fig.add_trace(go.Scatter3d(x=links[:, 0], y=links[:, 1], z=links[:, 2], mode='lines+markers',
            visible=bool(compare and projection != reference and len(xyz)), showlegend=False,
            line=dict(color='#48d4ef', width=2), name=label+' endpoints',
            marker=dict(color='#48d4ef', size=np.tile([3., 0., 0.], len(xyz))),
            text=np.repeat(ids, 3), hovertemplate='%{text} · '+label+'<extra></extra>'))
    fig.update_layout(height=720, width=None, autosize=True, title=None, showlegend=False,
                      margin=dict(l=0, r=155, t=10, b=5), uirevision='apical',
                      scene=dict(aspectmode='data', uirevision='apical',
                                 camera=dict(eye=dict(x=.75, y=-1.15, z=-2.05))))
    return fig


def apical_widget(records, *, initial=None, limit_um=30., previous=None, basal_meshes=None):
    """Keep the view fixed while comparing bands, signal processing or point subsets."""
    import ipywidgets as w
    import plotly.graph_objects as go
    from functools import lru_cache

    name = w.Dropdown(options=[(n.removeprefix('day4p5_'), n) for n in records],
                      value=initial or next(iter(records)), layout={'width':'122px'})
    methods = {'Straight · slider': 'fixed'}
    if 'tracking' in records[name.value]:
        methods = {'Tracked ridges':'tracked', 'Straight · matched depths':'same_depth', **methods,
                   'Mask provenance':'provenance', 'Selected start':'start', 'Used width':'used_um',
                   'Tracking support':'support'}
    if previous is not None:
        methods['Original mask · straight'] = 'original'
    method = w.Dropdown(options=list(methods.items()), layout={'width':'230px'})
    field = w.ToggleButtons(options=[('Processed', 'equalized'), ('Mean', 'mean')])
    mode = w.Dropdown(options=[('Nearby nuclei', 'near'), ('Review only', 'review'),
                               ('All nuclei', 'all'), ('Hide nuclei', 'off')], layout={'width':'165px'})
    extras = {}
    if 'nucleus_paths' in records[name.value]:
        projection = w.Dropdown(options=[('Tracked + tie-break', 'tracked'), ('Independent paths', 'independent'),
            ('Membrane flow', 'flow'), ('Tissue geometry', 'geometry'), ('Closest point', 'closest')],
            description='Nuclei', layout={'width':'290px'})
        mode.options = [('All nuclei', 'all'), ('Crypt necks', 'neck'), ('Necks to review', 'neck_review'),
                        ('For review', 'review'), ('Shifts ≥ 5 µm', 'move'), ('Tie-break moves', 'tie'),
                        ('Ambiguous paths', 'ambiguous'), ('Close before', 'before'), ('Close after', 'close'),
                        ('Hide nuclei', 'off')]
        mode.value = 'all'
        compare = w.Checkbox(value=False, description='Overlay closest', indent=False, layout={'width':'150px'})
        focus = w.Text(placeholder='Isolate cell ID', continuous_update=False, layout={'width':'155px'})
        extras = dict(projection=projection, compare=compare, focus=focus)
    paths = w.Checkbox(value=False, description='Show paths', indent=False, layout={'width':'124px'})
    native = w.Checkbox(value=False, description='Base mesh only', indent=False, layout={'width':'151px'})
    fixed = w.Checkbox(value=False, description='Fix Bcat scale', indent=False, layout={'width':'141px'})
    size = w.FloatSlider(value=4., min=1., max=7., step=.5, description='Point size',
                         continuous_update=False, layout={'width':'225px'})
    depth = w.FloatRangeSlider(value=tuple(records[name.value]['band_um']), min=0.,
                               max=min(r['offsets_um'][-1] for r in records.values()), step=.25,
                               description='Depth (µm)', continuous_update=False, readout_format='.2f',
                               layout={'width':'410px'})
    status = w.HTML()

    @lru_cache(maxsize=12)
    def get_band(organoid, interval, original):
        rec = (previous if original else records)[organoid]
        if interval == tuple(rec['band_um']):
            return {key: rec[key] for key in ('mean', 'equalized', 'coverage')}
        return apical_band(rec, interval, target_contrast=rec['source']['target_contrast'])

    def draw():
        choice = method.value
        rec = (previous if choice == 'original' else records)[name.value]
        depth.disabled = choice not in ('fixed', 'original')
        diagnostic = choice in ('provenance', 'start', 'used_um', 'support')
        field.disabled = fixed.disabled = diagnostic
        if not depth.disabled:
            band = get_band(name.value, tuple(depth.value), choice == 'original')
        elif diagnostic:
            band = rec
        else:
            t = rec['tracking']
            band = dict(mean=t['mean' if choice == 'tracked' else 'straight'], equalized=t[choice+'_equalized'])
        used = _selection(rec, mode.value, limit_um)
        flagged = _selection(rec, 'review', limit_um)
        options = {}
        if extras:
            compare.disabled = projection.value == 'closest'
            options = dict(projection=projection.value, compare=compare.value)
            if focus.value.strip():
                cell = focus.value.strip().split('_')[-1]
                used = np.array([s.split('_')[-1] == cell for s in rec['cell_id']])
        fig = plot_apical(rec, use=used, **options, field=field.value, band=band, nuclei=mode.value, limit=limit_um,
                          size=size.value, paths=paths.value, native=native.value, fixed_limits=fixed.value)
        n = len(fig.data[0].x)
        observed = np.isfinite(band['mean'][:n]).mean()
        if diagnostic:
            _show_diagnostic(fig, rec, choice)
            detail = method.label
        elif depth.disabled:
            t = rec['tracking']
            tip = np.column_stack((t['start'], t['used_um'], t['tracked']))[:n]
            fig.data[0].update(customdata=tip, hovertemplate=(
                'Bcat %{intensity:.0f}<br>Start %{customdata[0]:.2f} µm'
                '<br>Width %{customdata[1]:.2f} µm<extra></extra>'))
            detail = f"{method.label} · {observed:.2%} measured"
        else:
            coverage = (band['coverage'][:n] >= .999).mean()
            detail = f'{observed:.3%} measured · {coverage:.3%} full band'
        status.value = (f'<b>{name.label}</b> · {n:,} samples · {detail} · '
                        f'<b>{used.sum():,} of {len(used):,} nuclei shown</b>'
                        f' · {flagged.sum()} for review (&gt;{limit_um:g} µm or inside lumen)')
        if extras:
            status.value = (f'<b>{name.label}</b> · {detail} · {used.sum()} of {len(used)} nuclei shown'
                            f' · {sum(used & flagged)} flagged in final result'
                            + (' · cell ID overrides group' if focus.value.strip() else '')
                            + (' · cyan shows original endpoints' if compare.value and not compare.disabled else ''))
        return fig

    figure = go.FigureWidget(draw())
    overlay = {}
    if basal_meshes is not None:
        show = w.Checkbox(value=True, description='Show basal mesh', indent=False, layout={'width':'155px'})
        opacity = w.FloatSlider(value=.20, min=.05, max=.75, step=.05, readout_format='.0%',
                                description='Opacity', continuous_update=False, layout={'width':'305px'})
        overlay = dict(basal=show, opacity=opacity)
        figure.add_trace(go.Mesh3d(name='Basal mesh', color='#6994bc', opacity=opacity.value,
                                   visible=show.value, hoverinfo='skip', showlegend=False, showscale=False,
                                   lighting=dict(ambient=.55, diffuse=.8, specular=.1)))
        shell = figure.data[-1]

        def set_surface():
            v, f = basal_meshes[name.value]
            shell.update(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                         meta=name.value)
            # Keep the same physical frame when hiding the outer surface.
            for axis, coords in zip(('xaxis', 'yaxis', 'zaxis'), v.T):
                pad = .03 * np.ptp(coords)
                figure.layout.scene[axis].update(range=[coords.min()-pad, coords.max()+pad], autorange=False)

        def toggle(change):
            shell.visible = change['new']
            opacity.disabled = not shell.visible

        set_surface()
        show.observe(toggle, names='value')
        opacity.observe(lambda event: shell.update(opacity=event['new']), names='value')

    def redraw(change):
        if extras and change['owner'] is name and focus.value:
            # The focus change redraws with the new organoid and its own IDs.
            focus.value = ''
            return
        if method.value in ('fixed', 'original') and depth.value[0] >= depth.value[1]:
            status.value = 'Choose a nonzero depth interval. The previous projection remains visible.'
            return
        status.value = 'Updating the apical projection…'
        replacement = draw()
        with figure.batch_update():
            for old, new in zip(figure.data, replacement.data):
                old.update(new.to_plotly_json(), overwrite=True)
            if overlay and shell.meta != name.value:
                set_surface()

    for control in (name, method, field, mode, paths, native, fixed, depth, *extras.values()):
        control.observe(redraw, names='value')
    size.observe(lambda event: figure.data[2].marker.update(size=event['new']), names='value')
    def row(*controls):
        return w.HBox(controls, layout={'flex_flow':'row wrap'})

    controls = [name, method] if len(methods) > 1 else [name]
    rows = [row(*controls, field, mode, paths), row(depth, size, native, fixed)]
    if extras:
        rows.insert(1, row(projection, compare, focus))
    if overlay:
        rows.append(row(show, opacity))
    panel = w.VBox([*rows, status, figure])
    return panel, dict(figure=figure, name=name, method=method, field=field, mode=mode, paths=paths, depth=depth,
                       size=size, native=native, fixed=fixed, status=status, **overlay, **extras)


def _show_diagnostic(fig, record, choice):
    """Use every triangle, including those with no measured fluorescence."""
    t = record['tracking']
    trace = fig.data[0]
    n = len(trace.x)
    f = record['faces'] if n == len(record['vertices']) else record['sample_faces']
    fig.data[1].visible = False
    trace.update(i=f[:, 0], j=f[:, 1], k=f[:, 2], visible=True,
                 lighting=dict(ambient=.75, diffuse=.5, specular=.1))
    if choice in ('start', 'used_um'):
        title = 'Start (µm)' if choice == 'start' else 'Width (µm)'
        trace.update(intensity=t[choice][:n], cmin=0., cmax=4., colorscale='Plasma',
                     colorbar_title=title, hovertemplate=title+'  %{intensity:.2f}<extra></extra>')
        return
    if choice == 'provenance':
        values = record['provenance'][:n]
        labels = ['Supplied', 'Recovered', 'Tube']
        colors = ['#486889', '#05bb9a', '#f34e85']
    else:
        values = np.where(t['tracked'], 3, np.where(t['fallback'], 1, 2))[:n]
        labels = ['Fixed fallback', 'Straight ridge', 'Tracked']
        colors = ['#b2b9c9', '#ec9d45', '#047e89']
    scale = [[(i+j)/3, color] for i, color in enumerate(colors) for j in (0, 1)]
    trace.update(intensity=values.astype(float), cmin=.5, cmax=3.5, colorscale=scale,
                 colorbar=dict(title='', tickvals=[1, 2, 3], ticktext=labels),
                 text=np.asarray(labels)[values-1], hovertemplate='%{text}<extra></extra>')
