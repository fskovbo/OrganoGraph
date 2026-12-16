"""Notebook 24. Compare measured surface bands, transported tracks and nucleus paths."""
import numpy as np

from .apical import plot_apical
from .fluorescence import surface_display_limits


FIELDS = {
    '01 · Notebook 22': 'reference', '02 · Dense sampling': 'dense',
    '03 · 3D tensor': 'local', '04a · Apical guidance': 'apical_only',
    '04b · Both surfaces': 'direction', '05a · Tensor, matched band': 'tensor_matched',
    '05b · Apical, matched band': 'apical_matched', '05c · Both, coherent band': 'coherent',
    '05d · Residual correction': 'registered', '06 · Along ridges': 'filtered',
    'Deeper preference': 'deeper', 'Wider preference': 'wide',
}
DIAGNOSTICS = {
    'Start (µm)': ('start', 3.5), 'Width (µm)': ('width', 3.),
    'Basal contribution': ('basal_fraction', 1.), 'Local texture': ('strength', 1.),
    'Return error (µm)': ('roundtrip_um', 4.), 'Ridge coherence': ('ridge', .6),
    'Band supported': ('measured', 1.), 'Mask provenance': ('provenance', 3.)
}
NUCLEI = {'Selected paths':'selected', 'Notebook 23':'previous', 'Closest point':'closest',
          'Tensor guidance':'local', 'Apical guidance':'apical_only', 'Both · flow':'flow',
          'Both · independent':'independent', 'Both · tie-break':'direction'}


def _cycle_lines(rec, visible, cell, forward):
    """Show a small spatially distributed sample or the nearest completed routes."""
    c = rec['cycles']
    ids = np.flatnonzero(np.isfinite(c['error_um'])) if visible else np.array([], int)
    if len(ids):
        if cell is None:
            ids = np.random.default_rng(42).choice(ids, min(85, len(ids)), replace=False)
        else:
            tip = c['backward'][ids, 0]
            x = rec['nucleus_paths']['selected']['xyz'][cell]
            d = np.linalg.norm(tip-x, axis=1)
            ids = ids[np.argsort(d)[:6]]
    paths = c['forward' if forward else 'backward'][ids]
    xyz = np.pad(paths, ((0,0),(0,1),(0,0)), constant_values=np.nan).reshape(-1, 3)
    return dict(x=xyz[:,0], y=xyz[:,1], z=xyz[:,2], visible=bool(len(ids)),
                customdata=np.repeat(c['error_um'][ids], paths.shape[1]+1),
                text=np.repeat(ids.astype(str), paths.shape[1]+1))


def _use(rec, group, focus):
    prev, final = (rec['nucleus_paths'][k] for k in ('previous','selected'))
    if focus.strip():
        return np.array([s.split('_')[-1] == focus.strip().split('_')[-1] for s in rec['cell_id']])
    neck = final['neck']
    moved = final['choice'] > 0
    close = final['gap_um'] < 1.
    return {'all':np.ones_like(neck), 'neck':neck, 'review':final['review'], 'moved':moved,
            'neck_move':neck & moved, 'close':close, 'new':close & (prev['gap_um'] >= 1.),
            'large':final['change_um'] >= 3., 'off':np.zeros_like(neck)}[group]


def plot_lateral(rec, *, field='filtered', projection='selected', group='off', focus='',
                 processed=True, compare=False, paths=False, size=3., cycles=False):
    """Single figure for both the interactive viewer and reproducible previews."""
    import plotly.graph_objects as go
    used = _use(rec, group, focus)
    data = rec['dense']
    diag = field in DIAGNOSTICS
    if diag:
        key, top = DIAGNOSTICS[field]
        values = rec['provenance'] if key == 'provenance' else data[key]
        values = values.astype(float)
    else:
        values = data[('view_' if processed else 'mean_')+field]
    fig = plot_apical(rec, band=dict(equalized=values), projection=projection, use=used,
                      compare=compare, paths=paths, size=size, reference='previous')
    surf = fig.data[0]
    if diag:
        surf.update(cmin=0., cmax=top, colorscale='Plasma', name=field, colorbar_title=field,
                    hovertemplate=field+' %{intensity:.2f}<extra></extra>')
        if key == 'provenance':
            surf.update(cmin=.5, cmax=3.5, colorscale=[[0.,'#486889'],[.5,'#05bb9a'],[1.,'#f34e85']],
                        colorbar=dict(tickvals=[1,2,3], ticktext=['Supplied','Recovered','Tube']))
    else:
        lo, hi = surface_display_limits(data['view_reference' if processed else 'mean_reference'])
        label = 'Processed Bcat' if processed else ('Filtered Bcat' if field == 'filtered' else 'Mean Bcat')
        surf.update(cmin=lo, cmax=hi, name=label, colorbar_title=label,
                    hovertemplate=label+' %{intensity:.0f}<extra></extra>')
    r = rec['nucleus_paths'][projection]
    tip = [f"{old}<br>Shift from 23 {d:.2f} µm · Basal weight {w:.0%}"
           for old,d,w in zip(fig.data[2].customdata, r['change_um'][used], r['basal_fraction'][used])]
    fig.data[2].update(customdata=tip)
    cell = np.flatnonzero(used)[0] if focus.strip() and used.any() else None
    for forward, name, color in [(True,'Basal → apical','#ff9747'),(False,'Return','#39dfba')]:
        lines = _cycle_lines(rec, cycles, cell, forward)
        fig.add_trace(go.Scatter3d(**lines, mode='lines', name=name, line=dict(color=color, width=3),
                                   hovertemplate=name+' · track %{text} · return error %{customdata:.2f} µm<extra></extra>'))
    span = np.ptp(rec['vertices'], axis=0)
    zoom = np.clip(span.max()/span.min()/1.5, 1., 1.32)
    fig.update_layout(scene_camera_eye=dict(x=.54*zoom, y=-.82*zoom, z=-1.52*zoom))
    return fig


def lateral_widget(records, basal_meshes, *, initial=None):
    """Keep the physical frame and cell cohort fixed across comparisons."""
    import ipywidgets as w
    import plotly.graph_objects as go

    def choice(values, initial, width):
        return w.Dropdown(options=list(values.items()), value=initial, layout={'width':f'{width}px'})
    def check(title, width):
        return w.Checkbox(value=False, description=title, indent=False, layout={'width':f'{width}px'})
    name = choice({k.removeprefix('day4p5_'):k for k in records}, initial or next(iter(records)),120)
    method = choice({**FIELDS, **{k:k for k in DIAGNOSTICS}}, 'filtered',242)
    projection = choice(NUCLEI,'selected',201)
    group = choice({'All nuclei':'all','Crypt necks':'neck','Changed routes':'moved','Neck changes':'neck_move',
                    'Moves ≥ 3 µm':'large','Under 1 µm':'close','New close pairs':'new','Review flags':'review',
                    'Hide nuclei':'off'}, 'off',165)
    processed = w.ToggleButtons(options=[('Processed',True),('Before gain',False)])
    focus = w.Text(placeholder='Isolate cell ID', continuous_update=False, layout={'width':'135px'})
    paths, compare = check('Nucleus paths',137), check('Overlay 23',116)
    cycles, basal = check('Round trips',135), check('Basal mesh',115)
    opacity = w.FloatSlider(value=.12, min=.03, max=.65, step=.01, description='Opacity',
                            readout_format='.0%', continuous_update=False, layout={'width':'245px'})
    size = w.FloatSlider(value=3., min=1., max=7., step=.5, description='Point size',
                         continuous_update=False, layout={'width':'225px'})
    quick = w.Button(description='Compare with 22',layout={'width':'160px'})
    status = w.HTML()
    last = ['filtered']

    def build():
        processed.disabled = method.value in DIAGNOSTICS
        compare.disabled = projection.value == 'previous'
        fig = plot_lateral(records[name.value], field=method.value, projection=projection.value,
                           group=group.value, focus=focus.value, processed=processed.value,
                           paths=paths.value, compare=compare.value, cycles=cycles.value, size=size.value)
        detail = f"{name.label} · {method.label} · {len(fig.data[2].x)} nuclei"
        if focus.value.strip():
            detail += ' · ID overrides group'
        if compare.value and not compare.disabled:
            detail += ' · cyan shows notebook 23'
        if cycles.value:
            detail += ' · orange toward lumen · green return'
        status.value = detail
        return fig

    fig = go.FigureWidget(build())
    fig.add_trace(go.Mesh3d(name='Basal mesh', color='#6994bc', opacity=opacity.value,
                             visible=basal.value, hoverinfo='skip', showscale=False))
    outer = fig.data[-1]

    def shell():
        v, f = basal_meshes[name.value]
        outer.update(x=v[:,0], y=v[:,1], z=v[:,2], i=f[:,0], j=f[:,1], k=f[:,2], meta=name.value)
        for key, x in zip(('xaxis','yaxis','zaxis'), v.T):
            pad = .03*np.ptp(x)
            fig.layout.scene[key].update(range=[x.min()-pad,x.max()+pad], autorange=False)

    def redraw(event):
        if event['owner'] is name and focus.value:
            focus.value = ''
            return
        if method.value != 'reference':
            last[0] = method.value
        quick.description = 'Return to field' if method.value == 'reference' else 'Compare with 22'
        new = build()
        with fig.batch_update():
            for i, (old, replacement) in enumerate(zip(fig.data, new.data)):
                if i < 2 and outer.meta == name.value and event['owner'] not in (method, processed):
                    continue
                old.update(replacement.to_plotly_json(), overwrite=True)
            if outer.meta != name.value:
                shell()

    shell()
    quick.on_click(lambda _: setattr(method,'value',last[0] if method.value == 'reference' else 'reference'))
    for control in (name, method, projection, group, processed, focus, paths, compare, cycles):
        control.observe(redraw, names='value')
    basal.observe(lambda event: outer.update(visible=event['new']), names='value')
    opacity.observe(lambda event: outer.update(opacity=event['new']), names='value')
    size.observe(lambda event: fig.data[2].marker.update(size=event['new']), names='value')
    def row(*children):
        return w.HBox(children, layout={'flex_flow':'row wrap'})
    panel = w.VBox([row(name,method,processed,quick), row(projection,group,focus,paths,compare),
                    row(size,cycles,basal,opacity),status,fig])
    return panel, dict(figure=fig, name=name, projection=projection, group=group, method=method,
                       processed=processed, focus=focus, paths=paths, compare=compare, cycles=cycles,
                       size=size, basal=basal, opacity=opacity, quick=quick, status=status)



def cycle_section_widget(records, controls):
    """Inspect fluorescence around an actual forward and reverse membrane trace."""
    from .apical_nuclei import raw_sections
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display

    organoid = controls['name']
    def data():
        return records[organoid.value]['cycles']

    def index_at(q):
        err = data()['error_um']
        if not np.isfinite(err).any():
            return 0
        return int(np.nanargmin(abs(err-np.nanpercentile(err, q))))

    track = w.IntText(description='Track', value=index_at(50), layout={'width':'155px'})
    median = w.Button(description='Median error')
    high = w.Button(description='90th percentile')
    angle = w.IntSlider(value=0, min=0, max=180, step=15, description='Angle (°)', continuous_update=False)
    out = w.Output()

    def draw(change=None):
        c, i = data(), track.value
        with out:
            out.clear_output(wait=True)
            if not (0 <= i < len(c['steps'])) or not np.isfinite(c['error_um'][i]):
                print('Choose a completed track on the mesh.')
                return
            n = c['steps'][i]+1
            paths = [c['forward'][i,:n][::-1].astype(float), c['backward'][i,:n].astype(float)]
            heading = f"{organoid.label}   ·   Track {i}   ·   Return error {c['error_um'][i]:.2f} µm"
            fig = raw_sections(records[organoid.value], paths, ['Forward, shown in reverse','Return'],
                               ['#ff9747','#39dfba'], heading, angle.value)
            display(fig)
            plt.close(fig)

    def click(trace, points, state):
        if points.point_inds:
            track.value = int(trace.text[points.point_inds[0]])

    def select(percentile):
        i = index_at(percentile)
        if track.value == i:
            draw()
        else:
            track.value = i

    for t in controls['figure'].data[5:7]:
        t.on_click(click)
    organoid.observe(lambda _: select(50), names='value')
    median.on_click(lambda _: select(50))
    high.on_click(lambda _: select(90))
    track.observe(draw, names='value')
    angle.observe(draw, names='value')
    draw()
    return w.VBox([w.HBox([track, median, high, angle], layout={'flex_flow':'row wrap'}), out])

