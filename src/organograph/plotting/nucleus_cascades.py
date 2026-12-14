"""Local and whole-organoid inspection of proposed changes to nucleus assignments."""
from types import SimpleNamespace
import numpy as np

from .bcat_fitting import plot_bcat_nuclei_alignment
from .nucleus_assignment import _lines
from ..segmentation.nucleus_cascades import select_cascades, preview_moves
from ..segmentation.nucleus_assignment import AssignmentParameters
from ..segmentation.bcat_polygons import ChartError


SOURCE, MIDDLE, EMPTY = '#ff497b', '#28e2ff', '#ffae28'


def _view(record, cells):
    """Orient the native mesh with the proposed route running left to right."""
    net = record['net']
    if not cells:
        return np.zeros(3), np.eye(3), np.inf
    centers = [record['index'].regions[c].center for c in cells]
    normal = np.mean([net.cell_normals[c] for c in cells], axis=0)
    normal /= np.linalg.norm(normal)
    y = np.cross(normal, centers[-1]-centers[0])
    y /= np.linalg.norm(y)
    axes = np.column_stack((np.cross(y, normal), y, normal))
    center = np.mean(centers, axis=0)
    radius = max(np.linalg.norm(net.xyz[k]-center) for c in cells for k in net.cells[c]) + 4
    return center, axes, radius


def plot_cascade(record, mode, selection, case=None, *, stage='Overlay', show_deep=False,
                 show_inputs=False, point_size=6, show_links=True):
    """One route in isolation or the compatible set on the complete fixed surface."""
    import plotly.graph_objects as go
    scan = record['scans'][mode]
    before = scan['before']
    table = selection['proposals']
    ids = selection['selected'] if case is None else [case]
    highlight = table.loc[ids]
    moves = [m for k in ids for m in scan['routes'][k]]
    focus = []
    if case is not None:
        row = table.loc[case]
        focus = [int(c) for c in (row.source, row.middle, row['empty']) if c in record['index'].regions]
    if case is not None and row.reason == 'deep-only destination':
        moves = []
    after = selection['after'] if case is None else preview_moves(scan, [case]) if moves else before
    state = before if stage == 'Before' else after
    net, data = record['net'], record['data']
    surface = net.geometry.surface
    center, axes, radius = _view(record, focus)

    def local(points):
        return (np.asarray(points)-center) @ axes

    def nearby(points):
        return np.linalg.norm(points-center, axis=-1) <= radius

    faces = surface.f
    if focus:
        faces = faces[nearby(surface.centres) & (net.geometry.normals @ axes[:, 2] > 0)]
    vertices, triangle_index = np.unique(faces, return_inverse=True)
    mesh = SimpleNamespace(v=local(surface.v[vertices]), f=triangle_index.reshape(-1, 3))
    fig = plot_bcat_nuclei_alignment(mesh, record['intensity'][vertices],
        np.array([], int), np.array([]), color_limits=record['color_limits'],
        distance_limits=(0.,20.), fig_size=(980,625))
    fig.data[0].update(showscale=False)

    # Display offsets keep markers and guides visible above the local triangles.
    # The default orthographic view preserves their exact in-plane positions.
    lift = .022*radius if focus else 0.

    def lines(name, pieces, color, width, dash='solid', offset=0.):
        x,y,z = _lines(local(np.asarray(pieces).reshape(-1,2,3))).T
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z+offset, mode='lines', name=name, hoverinfo='skip',
            showlegend=bool(len(x)), line=dict(color=color, width=width, dash=dash)))

    edges = data['edges']
    segments = data['segments'] + .035*net.geometry.normals[data['segment_faces']][:,None]
    visible = nearby(segments.mean(axis=1))
    if focus:
        visible &= net.geometry.normals[data['segment_faces']] @ axes[:,2] > 0
    lines('Fixed boundaries', segments[visible], '#e0e0e6', 1.6)
    for column, color, label in [('source', SOURCE, 'Surplus patch'),
                                 ('middle', MIDDLE, 'Middle patch'), ('empty', EMPTY, 'Vacancy')]:
        patches = set(highlight[column]) - {-1}
        edge_ids = edges.loc[edges.cell_a.isin(patches) | edges.cell_b.isin(patches), 'edge_id']
        mask = visible & np.isin(data['segment_edge'], edge_ids)
        lines(label, segments[mask] + .02*net.geometry.normals[data['segment_faces'][mask]][:,None], color, 5)

    def markers(label, xyz, color, size, symbol, text):
        xyz = np.asarray(xyz).reshape(-1,3)
        if not focus and len(xyz):
            xyz = xyz + .45*net.geometry.normals[net.geometry.tree.query(xyz)[1]]
        x,y,z = local(xyz).T
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z+lift, mode='markers', name=label,
            marker=dict(size=size, color=color, symbol=symbol, line=dict(color='#152235', width=1)),
            text=text, hovertemplate='%{text}<extra></extra>', showlegend=bool(len(x))))

    n = scan['nuclei']
    def labels(rows, assigned):
        return [f"{n.cell_id.iloc[i]}<br>Depth {n.projection_depth_um.iloc[i]:.2f} µm"
                f"<br>Patch {assigned[i] if assigned[i]>=0 else 'unassigned'}"
                f"<br>Previous method · {before['method'][i]}" for i in rows]

    # Use the same context in all three views. Color identifies a nucleus by its
    # role before the proposed shift, even when it changes patches.
    extras = highlight.extra_row.to_numpy(int)
    residents = highlight.loc[highlight.middle >= 0,'middle_row'].to_numpy(int)
    affected = np.r_[extras,residents]
    context = nearby(before['positions'])
    context[affected] = False
    ordinary = context & ~scan['deep']
    for mask, label, color, symbol in [
            (ordinary & (before['assigned']>=0), 'Other assigned', '#ffffff', 'circle'),
            (ordinary & (before['assigned']<0), 'Other excess', '#ff799e', 'x'),
            (context & scan['deep'] & show_deep, 'Deep · unchanged', '#c497ff', 'diamond')]:
        rows = np.flatnonzero(mask)
        markers(label, before['positions'][rows], color, point_size*.62, symbol, labels(rows, before['assigned']))
    for rows, label, color in [(extras, 'Extra nucleus', SOURCE), (residents, 'Middle resident', MIDDLE)]:
        markers(label, state['positions'][rows], color, point_size, 'circle', labels(rows, state['assigned']))
    paths = []
    if stage=='Overlay':
        for m in moves:
            paths.extend(np.stack([m.path[:-1],m.path[1:]], axis=1))
    lines('Movement', paths, '#fff3bb', 5, offset=.7*lift)
    old = [m.row for m in moves] if stage=='Overlay' else []
    markers('Before shift', before['positions'][old], '#ffffff', point_size+2, 'circle-open',
            labels(old, before['assigned']))
    prior = [i for i in affected if show_inputs and np.linalg.norm(scan['initial'][i]-before['positions'][i])>1e-6]
    markers('Before step 4', scan['initial'][prior], '#d0ffa8', point_size+1, 'diamond-open',
            [str(n.cell_id.iloc[i]) for i in prior])
    # Dashed pointers to patch centers are assignment indicators, not trajectories.
    pointers, centers = [], []
    if show_links:
        for i in affected:
            patch = state['assigned'][i]
            if patch >= 0:
                region = record['index'].regions[patch]
                centers.append(region.center)
                try:
                    pieces,_ = region.chart.line(state['positions'][i], region.center)
                    pointers.extend(pieces)
                except ChartError:
                    continue
    lines('Assigned center', pointers, '#d1d8e6', 3, 'dot', .5*lift)
    markers('Patch center', centers, '#ffffff', 4, 'x', ['Assigned patch center']*len(centers))
    heading = f"{record['name']} · {mode} · {stage}"
    if case is not None:
        heading += '  |  ' + ' → '.join(map(str,focus))
    else:
        heading += f"  |  {len(ids)} proposed matches"
    fig.update_layout(title=dict(text=heading, x=.02, font=dict(size=16)),
        margin=dict(l=0, r=0, t=48, b=0), autosize=True, width=None,
        legend=dict(x=1, xanchor='right', y=1, font=dict(size=11), bgcolor='rgba(255,255,255,.82)'),
        scene_camera=dict(eye=dict(x=0,y=0,z=1.5),up=dict(x=0,y=1,z=0),projection=dict(type='orthographic')),
        uirevision='cascade', scene_uirevision='cascade')
    if focus:
        fig.update_scenes(aspectmode='manual',aspectratio=dict(x=1.95,y=1.95,z=1.95))
        for axis in ('xaxis','yaxis','zaxis'):
            fig.layout.scene[axis].update(autorange=False,range=[-radius,radius])
    else:
        for axis in ('xaxis','yaxis','zaxis'):
            fig.layout.scene[axis].update(autorange=True)
    return fig


def cascade_widget(records, *, initial_organoid='day4p5_A06_31',
                   max_step_um=AssignmentParameters.max_entry_um, include_deep_only=False):
    """Compare local alternatives on a copy or inspect the compatible set together."""
    import ipywidgets as w
    import plotly.graph_objects as go
    from html import escape
    organoid = w.Dropdown(options=list(records), value=initial_organoid, description='Organoid')
    projection = w.ToggleButtons(options=[('Corrected','corrected'),('Raw','raw')])
    stage = w.ToggleButtons(options=['Before','Overlay','After'], value='Overlay')
    scope = w.Dropdown(options=['Selected','Competing','Over limit','Protected','Whole organoid'],
                       description='View', layout={'width':'250px'})
    case = w.Dropdown(options=[], description='Route', layout={'width':'440px'})
    prev, nxt = w.Button(description='‹',layout={'width':'38px'}), w.Button(description='›',layout={'width':'38px'})
    limit = w.FloatSlider(value=max_step_um, min=0, max=max(6.,max_step_um), step=.25, description='Max µm',
                          continuous_update=False, readout_format='.2f')
    include = w.Checkbox(value=include_deep_only, description='Allow deep-only destinations', indent=False)
    deep = w.Checkbox(value=False, description='Show deep nuclei', indent=False, layout={'width':'170px'})
    inputs = w.Checkbox(value=True, description='Show step 4 inputs', indent=False, layout={'width':'185px'})
    links = w.Checkbox(value=True, description='Link to centers', indent=False, layout={'width':'155px'})
    size = w.FloatSlider(min=2, max=10, step=.5, value=6, description='Point size', continuous_update=False)
    status = w.HTML()
    state = dict(organoid=organoid, projection=projection, scope=scope, case=case, stage=stage, limit=limit,
                 include=include, deep=deep, inputs=inputs, size=size, links=links, status=status)
    busy = False

    def redraw(change=None):
        if busy:
            return
        record = records[organoid.value]
        scan = record['scans'][projection.value]
        selected = state['selection']
        k = case.value
        overview = scope.value=='Whole organoid' or k is None
        figure = plot_cascade(record, projection.value, selected, None if overview else k,
                              stage=stage.value, point_size=size.value, show_deep=deep.value or include.value,
                              show_links=links.value, show_inputs=inputs.value)
        detail = ''
        if not overview:
            r = selected['proposals'].loc[k]
            detail = f" &nbsp; <b>{escape(r.reason)}</b>"
            for i, length in [(r.extra_row,r.extra_um),(r.middle_row,r.middle_um)]:
                if i < 0:
                    continue
                label = escape(str(scan['nuclei'].cell_id.iloc[i]))
                distance = f'{length:.2f} µm' if np.isfinite(length) else 'fixed'
                detail += f" &nbsp; {label} · {escape(str(scan['before']['method'][i]))} → {distance}"
            if r.deep_only:
                detail += ' &nbsp; <b>Deep nucleus present</b>'
        elif scope.value!='Whole organoid':
            detail = ' &nbsp; No routes in this category. Showing the whole organoid.'
        status.value = (f"<b>{len(selected['selected'])} proposed matches</b> across "
                        f"{len(selected['audit'])} unassigned patches.{detail}")
        if 'figure' not in state:
            state['figure'] = go.FigureWidget(figure)
            return
        current = state['figure']
        keep = change and change['owner'] in (stage,deep,inputs,links,size)
        layout = figure.layout.to_plotly_json()
        if keep:
            layout['scene']['camera'] = current.layout.scene.camera.to_plotly_json()
        with current.batch_update():
            for old, new in zip(current.data,figure.data):
                old.update(new.to_plotly_json(), overwrite=True)
            current.update_layout(layout)

    def refresh(change=None):
        nonlocal busy
        scan = records[organoid.value]['scans'][projection.value]
        result = select_cascades(scan, limit.value, include.value)
        old_selection = state.get('selection')
        state['selection'] = result
        reasons = {'Selected':['selected'], 'Competing':['competing route'], 'Over limit':['distance limit'],
                   'Protected':['locked patch','deep-only destination','no valid surface route']}
        table = result['proposals']
        order = ['empty','longest_um'] if scope.value=='Selected' else ['longest_um','empty']
        rows = table[table.reason.isin(reasons.get(scope.value, []))].sort_values(order)
        options = []
        for j,r in enumerate(rows.itertuples(),1):
            route = ' → '.join(str(c) for c in (r.source,r.middle,r.empty) if c>=0)
            dist = f'{r.longest_um:.2f} µm' if np.isfinite(r.longest_um) else r.reason
            options.append((f'{j}/{len(rows)} · {route} · {dist}',r.Index))
        busy = True
        try:
            old = case.value
            case.options = options
            case.disabled = prev.disabled = nxt.disabled = not options
            if options:
                chosen = options[0][1]
                if change and change['owner'] in (limit,include) and old in rows.index:
                    chosen = old
                elif change and change['owner'] is projection and old is not None:
                    destination = old_selection['proposals'].at[old,'empty']
                    same = rows.index[rows['empty']==destination]
                    if len(same):
                        chosen = same[0]
                case.value = chosen
        finally:
            busy = False
        redraw()

    def step(amount):
        case.index = (case.index+amount) % len(case.options)

    refresh()
    prev.on_click(lambda _: step(-1))
    nxt.on_click(lambda _: step(1))
    for control in (organoid,projection,scope,limit,include):
        control.observe(refresh,names='value')
    for control in (case,stage,size,deep,inputs,links):
        control.observe(redraw,names='value')
    controls = [w.HBox([organoid,projection]), w.HBox([scope,prev,case,nxt]), w.HBox([stage,size]),
                w.HBox([limit,include]), w.HBox([links,inputs,deep]), status, state['figure']]
    return w.VBox(controls), state
