"""Inspect the apical Bcat fit and its direct nucleus occupancy."""
import numpy as np

from .apical import plot_apical
from .fluorescence import surface_display_limits


BORDERS = {
    'Single': ('#19142f', 1.8), 'Unresolved': ('#ada6b9', 2.),
    'Empty': ('#44e9fe', 3.5), 'Multiple': ('#fe478a', 3.5),
    'Empty / multiple': ('#ffffff', 4.), 'Weak': ('#ffa336', 3.2),
}
FIELDS = {'26 · Apical Bcat':'view_joint_filtered', 'Tracked mean with gain':'view_joint',
          'Fitting evidence':'evidence'}


def _classes(rec, preview, mode):
    edges = rec['edges']
    counts = rec['patches'].set_index('patch_id')['preview_occupancy' if preview else 'occupancy']
    a, b = [edges[key].map(counts).fillna(-1).to_numpy(int) for key in ('cell_a', 'cell_b')]
    empty = (a == 0) | (b == 0)
    if mode == 'assignments':
        # A patch can contain a projected nucleus and still lack an owner.
        vacant = rec['patches'].loc[rec['patches'].vacant, 'patch_id']
        empty = (edges.cell_a.isin(vacant) | edges.cell_b.isin(vacant)).to_numpy()
    multi = (a > 1) | (b > 1)
    groups = np.select([empty & multi, multi, empty, (a < 0) | (b < 0)],
                       ['Empty / multiple', 'Multiple', 'Empty', 'Unresolved'], default='Single')
    if mode == 'conflicts':
        groups[~(multi | empty)] = ''
    elif mode == 'support':
        groups[:] = 'Single'
        groups[edges.weak] = 'Weak'
    elif mode == 'off':
        groups[:] = ''
    return groups, a, b


def _lines(fig, rec, preview, mode):
    """Raise the display lines slightly above the surface to avoid occlusion."""
    import plotly.graph_objects as go

    groups, a, b = _classes(rec, preview, mode)
    edge = rec['segment_edge']
    faces = rec['sample_faces'][rec['segment_faces']]
    v = rec['sample_xyz'][faces]
    n = np.cross(v[:, 1]-v[:, 0], v[:, 2]-v[:, 0])
    offset = .10*n/np.linalg.norm(n, axis=1, keepdims=True)
    lifted = rec['segments']+offset[:, None, :]
    # A single shared curve per side. Insert a break only at the end of a side.
    last = np.r_[edge[:-1] != edge[1:], True]
    mask = np.column_stack((np.ones(len(last), bool), last, last))
    xyz = np.pad(lifted, ((0,0), (0,1), (0,0)), constant_values=np.nan)[mask].astype(np.float32)
    ids = np.repeat(edge, mask.sum(axis=1))
    table = rec['edges']
    details = np.column_stack((table.cell_a, a, table.cell_b, b, table.support)).astype(np.float32)
    hover = ('Patch %{customdata[0]} · %{customdata[1]} nuclei<br>'
             'Patch %{customdata[2]} · %{customdata[3]} nuclei<br>'
             'Edge support %{customdata[4]:.0%}<extra></extra>')
    if mode == 'assignments':
        assigned = (~rec['patches'].set_index('patch_id').vacant).astype(np.float32)
        details = np.column_stack((details, table.cell_a.map(assigned), table.cell_b.map(assigned)))
        hover = ('Patch %{customdata[0]} · %{customdata[1]} projected · %{customdata[5]} assigned<br>'
                 'Patch %{customdata[2]} · %{customdata[3]} projected · %{customdata[6]} assigned<extra></extra>')
    for label, (color, width) in BORDERS.items():
        use = groups[ids] == label
        x, y, z = xyz[use].T
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode='lines', name=label, visible=bool(len(x)),
            line=dict(width=width, color=color), customdata=details[ids[use]],
            hovertemplate=hover))


def plot_polygons(rec, *, field='view_joint_filtered', borders='all', group='all',
                  preview=False, size=3., focus=''):
    """Rotatable mesh with fixed endpoints in both assignment views."""
    t = rec['nuclei']
    owner = t.preview_patch if preview else t.patch_id
    count = t.preview_occupancy if preview else t.occupancy
    filters = {'all':np.ones(len(t), bool), 'multi':count > 1, 'none':count == -1,
               'single':t.supported_single, 'changed':t.changed, 'off':np.zeros(len(t), bool)}
    if 'basal_owner' in t:
        filters['basal'] = t.basal_owner < 0
    use = np.asarray(filters[group])
    if focus.strip():
        use = np.array([s.split('_')[-1] == focus.strip().split('_')[-1] for s in t.cell_id])
    fig = plot_apical(rec, band=dict(equalized=rec[field]), use=use, size=size)
    title = 'Evidence' if field == 'evidence' else 'Apical Bcat'
    fig.data[0].update(colorbar_title=title, hovertemplate=title+'  %{intensity:.2f}<extra></extra>')
    tips = []
    for i in np.flatnonzero(use):
        row = t.iloc[i]
        text = (f'Patch {owner[i]} · {count[i]} nuclei<br>Margin {row.margin_um:.2f} µm'
                if count[i] >= 0 else ('Overlapping polygons' if row.hits else 'No valid polygon'))
        if row.changed:
            text += f'<br>Direct {row.patch_id} → Preview {row.preview_patch}'
        if row.review:
            text += '<br>Route flagged for review'
        if row.reason != 'hit':
            text += f'<br>Route fallback · {row.reason}'
        if 'basal_owner' in t:
            text += '<br>Basal ' + ('unassigned' if row.basal_owner < 0 else f'patch {row.basal_owner}')
            if row.second_layer_flag:
                text += ' · depth flag'
        tips.append(text)
    rim = np.select([count < 0, preview & t.changed], ['#ffffff', '#38ff9e'], default='#251632')
    sizes = size*np.select([count < 0, preview & t.changed, count > 1], [1.85, 1.6, 1.2], default=1.)
    fig.data[2].update(customdata=tips, marker_size=sizes[use], marker_line_color=rim[use],
                       marker_line_width=1.)
    _lines(fig, rec, preview, borders)
    return fig


def polygon_widget(records, *, initial=None):
    """Update overlays in place, keeping the camera fixed for the same organoid."""
    import ipywidgets as w
    import plotly.graph_objects as go

    def choice(values, width, value=None):
        return w.Dropdown(options=list(values.items()), value=value or next(iter(values.values())),
                          layout={'width':f'{width}px'})
    name = choice({k.split('day4p5_')[-1]:k for k in records}, 120, initial)
    field = choice(FIELDS, 200)
    borders = choice({'Occupancy':'all', 'Conflicts only':'conflicts',
                      'Edge support':'support', 'Hide borders':'off'}, 155)
    groups = {'All nuclei':'all', 'Sharing a patch':'multi', 'No unique hit':'none',
              'Supported singles':'single', 'Preview changes':'changed', 'Hide nuclei':'off'}
    if all('basal_owner' in rec['nuclei'] for rec in records.values()):
        groups['Unassigned on basal side'] = 'basal'
    group = choice(groups, 207)
    preview = w.Checkbox(value=False, description='Edge preview', indent=False, layout={'width':'135px'})
    size = w.FloatSlider(value=3., min=1., max=6., step=.5, description='Point size',
                         continuous_update=False, layout={'width':'225px'})
    focus = w.Text(placeholder='Isolate cell ID', continuous_update=False, layout={'width':'145px'})
    status = w.HTML()

    def build():
        rec = records[name.value]
        c = rec['patches']['preview_occupancy' if preview.value else 'occupancy']
        figure = plot_polygons(rec, field=field.value, borders=borders.value, group=group.value,
                               preview=preview.value, size=size.value, focus=focus.value)
        stage = f'{rec["nuclei"].changed.sum()} alternative labels' if preview.value else 'Direct hits'
        status.value = (f'<b>{stage}</b> · {(c == 0).sum()} empty · {(c == 1).sum()} single · '
                        f'{(c > 1).sum()} multiple · {(rec["direct"].hits != 1).sum()} unmatched '
                        f'· {len(figure.data[2].x)} nuclei shown')
        return figure

    fig = go.FigureWidget(build())

    def redraw(event):
        if event['owner'] is name and focus.value:
            focus.value = ''
        updated = build()
        with fig.batch_update():
            for i, (before, after) in enumerate(zip(fig.data, updated.data)):
                if i < 2 and event['owner'] not in (name, field):
                    continue
                if i >= 4 and event['owner'] not in (name, borders, preview):
                    continue
                before.update(after.to_plotly_json(), overwrite=True)
    for control in (name, field, borders, group, preview, size, focus):
        control.observe(redraw, names='value')

    def row(*children):
        return w.HBox(children, layout={'flex_flow':'row wrap'})
    panel = w.VBox([row(name, field, borders, group), row(preview, size, focus), status, fig])
    return panel, dict(figure=fig, name=name, field=field, borders=borders, group=group,
                       preview=preview, size=size, focus=focus, status=status)


def local_view(rec, case, *, field='view_joint_filtered', preview=False, radius=7.):
    """Show one connected side of a fold in the tangent plane of the selected face."""
    import igl
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from ..projection.membrane_tracking import _basis

    v, f = rec['sample_xyz'], rec['sample_faces']
    if '_local' not in rec:
        xyz = np.asarray(v, float)
        rec['_local'] = (xyz[f].mean(axis=1), igl.per_face_normals(xyz, f),
                         igl.triangle_triangle_adjacency(f)[0],
                         igl.point_mesh_squared_distance(rec['projected_xyz'], xyz, f)[1])
    centers, normals, neighbors, nuc_faces = rec['_local']
    kind, k = case
    t = rec['nuclei']
    owner = t.preview_patch if preview else t.patch_id
    if kind == 'patch':
        candidates = np.flatnonzero(rec['face_patch'] == k)
        points = centers[candidates]
        seed = candidates[np.argmin(np.linalg.norm(points-points.mean(axis=0), axis=1))]
        origin = centers[seed]
        title = f'Patch {k} · {(owner == k).sum()} nuclei'
    else:
        origin, seed = rec['projected_xyz'][k], nuc_faces[k]
        row = t.iloc[k]
        title = f'{row.cell_id} · ' + (f'patch {owner[k]}' if owner[k] >= 0 else 'no unique polygon')
        if row.changed:
            title += f' · direct {row.patch_id} → preview {row.preview_patch}'
    normal = normals[seed]
    axes = _basis(normal[None])[0].T
    allowed = (normals @ normal > .2) & (np.linalg.norm(centers-origin, axis=1) < 1.6*radius)
    keep = np.zeros(len(f), bool)
    keep[seed] = True
    stack = [seed]
    while stack:
        for j in neighbors[stack.pop()]:
            if j >= 0 and allowed[j] and not keep[j]:
                keep[j] = True
                stack.append(j)
    values = rec[field]
    local = values[np.unique(f[keep])]
    lo, hi = surface_display_limits(local if np.isfinite(local).any() else values)
    ids, triangles = np.unique(f[keep & np.isfinite(values[f]).all(axis=1)], return_inverse=True)
    uv = (v[ids]-origin)@axes
    fig, panels = plt.subplots(1, 2, figsize=(10., 5.2), layout='constrained')
    for ax in panels:
        ax.set_facecolor('#e1e6eb')
        if len(ids):
            ax.tripcolor(*uv.T, triangles.reshape(-1, 3), values[ids], shading='gouraud',
                         cmap='viridis', vmin=lo, vmax=hi)
        ax.set(xlim=(-radius,radius), ylim=(-radius,radius), aspect='equal', xticks=[], yticks=[])
    panels[0].set_title('Bcat' if field != 'evidence' else 'Fitting evidence')
    panels[0].plot([-radius+1, -radius+4], [-radius+1]*2, color='white', lw=3)
    panels[0].text(-radius+2.5, -radius+1.35, '3 µm', color='white', ha='center',
                   backgroundcolor='#19142f99')
    ax = panels[1]
    ax.set_title('Shared-edge preview' if preview else 'Direct occupancy')
    style = _classes(rec, preview, 'all')[0][rec['segment_edge']]
    for label, (color, width) in BORDERS.items():
        use = keep[rec['segment_faces']] & (style == label)
        ax.add_collection(LineCollection((rec['segments'][use]-origin)@axes,
                                         colors=color, linewidths=width*.47))
    near = keep[nuc_faces]
    xy = (rec['projected_xyz']-origin)@axes
    ax.scatter(*xy[near].T, s=35, c='white', edgecolors='#251632', linewidths=1.)
    ax.scatter(0, 0, s=90, c='#ff952e' if kind == 'nucleus' else 'none',
               edgecolors='#17132a' if kind == 'nucleus' else 'white', linewidths=1.5)
    fig.suptitle(title)
    return fig


def inspection_widget(records, controls):
    """Link the mesh's visible marker IDs to a close-up, including empty patch choices."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display

    choice = w.Dropdown(layout={'width':'340px'}, description='Inspect')
    prev, nxt = w.Button(description='Previous'), w.Button(description='Next')
    output = w.Output()
    name = controls['name']

    def show(event=None):
        if choice.value is None:
            return
        fig = local_view(records[name.value], choice.value, preview=controls['preview'].value,
                         field=controls['field'].value)
        with output:
            output.clear_output(wait=True)
            display(fig)
        plt.close(fig)

    def options(event=None):
        rec = records[name.value]
        t, p = rec['nuclei'], rec['patches']
        rows = []
        for i in t.sort_values(['changed', 'cell_id'], ascending=[False, True]).index:
            label = t.cell_id[i].split('_')[-1]
            note = 'edge preview' if t.changed[i] else (
                f'patch {t.patch_id[i]} · {t.occupancy[i]} nuclei' if t.hits[i] == 1 else 'no unique hit')
            rows.append((f'{label} · {note}', ('nucleus', i)))
        rows += [(f'Empty patch {k}', ('patch', k)) for k in p.loc[p.occupancy == 0, 'patch_id']]
        choice.options = rows
        show()

    def click(trace, points, state):
        if points.point_inds:
            ids = records[name.value]['cell_id']
            choice.value = ('nucleus', int(np.flatnonzero(ids == trace.text[points.point_inds[0]])[0]))

    options()
    choice.observe(show, names='value')
    name.observe(options, names='value')
    for key in ('preview', 'field'):
        controls[key].observe(show, names='value')
    controls['figure'].data[2].on_click(click)
    prev.on_click(lambda _:setattr(choice, 'index', (choice.index-1)%len(choice.options)))
    nxt.on_click(lambda _:setattr(choice, 'index', (choice.index+1)%len(choice.options)))
    return w.VBox([w.HBox([choice, prev, nxt]), output])
