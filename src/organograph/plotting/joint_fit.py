"""Inspect joint Bcat fitting checkpoints and the final assignments."""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .adaptive import _panel, plot_projection_pair
from .binarization import link_surface_cameras
from ..segmentation.bcat_polygons import _basis

STAGES = {14: '14 · Initial polygons', '14b': '14b · Early splits', 15: '15 · Assignment',
          16: '16 · Joint fit', 17: '17 · Topology', 18: '18 · Crowding',
          19: '19 · Elongated pairs', 20: '20 · Fill vacancies'}
SUBSETS = {'all': 'All projected', 'flag': 'Possible second layer', 'matched_flag': 'Flagged and assigned',
           'unmatched': 'Unmatched, unflagged', 'multiple': 'Multiple unflagged', 'change': 'Moved or reassigned',
           'near': 'Within 0.5 µm of edge', 'close': 'Neighbor under 1 µm', 'none': 'Hide nuclei'}
EDGES = {'vacant': 'Vacant patches', 'empty': 'No nucleus inside', 'occupied_vacant': 'Vacant with nuclei',
         'divider': 'Early dividers', 'late': 'All late dividers',
         'elongated': 'Stage 19 dividers', 'filled': 'Filled patches', 'edited': 'Edited patches', 'weak': 'Weak edges',
         'shape_alert': 'Shape alerts', 'multiple': 'Multiple unflagged', 'protected': 'Protected',
         'all': 'All edges', 'off': 'No edges'}
ACCENTS = {'vacant': '#ff873b', 'empty': '#ff873b', 'occupied_vacant': '#ff60d2',
           'divider': '#ff873b', 'late': '#ff873b', 'elongated': '#ff873b', 'filled': '#ff873b', 'edited': '#ff60d2', 'weak': '#ff873b', 'shape_alert': '#ff60d2',
           'multiple': '#ff60d2', 'protected': '#73fbe3', 'all': 'white', 'off': 'white'}
ASSIGNED, UNMATCHED, FLAGGED, REFERENCE = '#75f7ff', '#ff5966', '#ffd359', '#c4e7ff'


def load_records(sources):
    from ast import literal_eval

    records = {}
    for name, info in sources.items():
        folder = Path(info['folder'])
        with np.load(info['reference']) as z, np.load(info['field']) as f:
            mesh = SimpleNamespace(v=z['vertices_xyz_um'], f=z['faces'].astype(np.int32))
            normals = z['normals_xyz']
            field = dict(mean=f['mean'], equalized=f['equalized'])
        splits = pd.read_csv(folder/'14b_proposals.csv')
        splits = splits.loc[splits.accepted.astype(bool)]
        dividers = set(splits.wall.map(literal_eval))
        groups = {}
        reviewed, moves = None, None
        if 'review_folder' in info:
            review_dir = Path(info['review_folder'])
            reviewed = pd.read_csv(review_dir/'19_splits.csv').query('accepted == True')
            moves = pd.read_csv(review_dir/'20_moves.csv').query("reason == 'Selected'")
        for stage in STAGES:
            path = folder
            if stage == 18:
                if 'crowding_folder' not in info:
                    continue
                path = Path(info['crowding_folder'])
            if stage in (19, 20):
                if reviewed is None:
                    continue
                path = review_dir
            edges, patches, nuclei = (pd.read_csv(path/f'{stage}_{label}.csv')
                                      for label in ('edges', 'patches', 'nuclei'))
            edges['divider'] = [e in dividers for e in zip(edges.corner_a, edges.corner_b)]
            edges['elongated'] = False
            patches['filled'] = False
            if stage in (19, 20):
                walls = set(reviewed.wall.map(literal_eval))
                edges['elongated'] = [e in walls for e in zip(edges.corner_a, edges.corner_b)]
                patches['filled'] = patches.cell_id.isin(moves.target)
            edges['late'] = False
            if stage in (18, 19, 20):
                # A later cut can subdivide an earlier wall. Compare the two
                # final cells' origins to identify every surviving segment.
                log = pd.read_csv(Path(info['crowding_folder'])/'18_proposals.csv').query('accepted')
                roots = dict(zip(log.child, log.root))
                if stage in (19, 20):
                    for row in reviewed.itertuples():
                        roots[row.child] = roots.get(row.parent, row.parent)
                edges['late'] = edges.cell_a.replace(roots) == edges.cell_b.replace(roots)
            with np.load(path/f'{stage}.npz') as z:
                segments = z['segments'].astype(np.float32)
                lift = normals[mesh.f[z['segment_faces']]].mean(axis=1).astype(np.float32)
                groups[stage] = dict(edges=edges, patches=patches, nuclei=nuclei,
                                     segments=segments, raised=segments+.06*lift[:, None],
                                     ids=z['segment_edge'])
        log = pd.read_csv(folder/'17_proposals.csv')
        records[name] = dict(name=name, mesh=mesh, fields={'optimized': field}, normals=normals,
                             tree=cKDTree(mesh.v), groups=groups, color_limits=info['color_limits'],
                             edits=log.loc[log.accepted.astype(bool)], splits=splits, folder=folder,
                             elongated=reviewed, moves=moves)
    return records


def _latest(record):
    groups = record['groups']
    return groups[next(reversed(groups))]


def _surface(record, mode, field, side):
    base, missing, layout = _panel(record, 'optimized', field, side, methods={'optimized': 'Bcat'})
    for trace in (base, missing):
        trace.update(name=STAGES[mode], showscale=False, hoverinfo='skip', hovertemplate=None,
                     text=None, customdata=None)
    return base, missing, layout


def _subset(pair, key):
    a, b = [g['nuclei'] for g in pair]
    multiple = pair[1]['patches'].query('ordinary_inside > 1').cell_id
    changed = (a.containing_patch != b.containing_patch) | (a.assigned_patch != b.assigned_patch)
    distance = np.linalg.norm((a[['x','y','z']]-b[['x','y','z']]).to_numpy(), axis=1)
    if a.assignment_status.eq('containment only').any() or b.assignment_status.eq('containment only').any():
        changed = a.containing_patch != b.containing_patch
    mask = dict(all=True, flag=b.second_layer_flag,
                matched_flag=b.second_layer_flag & (b.assigned_patch >= 0),
                unmatched=b.assignment_status.eq('unmatched') & ~b.second_layer_flag,
                multiple=b.containing_patch.isin(multiple), change=changed | (distance > .25),
                near=b.near_edge, close=b.nearest_um < 1., none=False)[key]
    return np.flatnonzero(b.valid & mask)


def _highlight(group, key):
    edges, patches = group['edges'], group['patches']
    if key in ('off', 'all'):
        return np.zeros(len(group['ids']), bool)
    if key in ('weak','divider','late','elongated'):
        use = edges[key]
    else:
        if key == 'multiple':
            mask = patches.ordinary_inside > 1
        elif key == 'empty':
            mask = patches.inside_count == 0
        elif key == 'occupied_vacant':
            mask = patches.vacant & (patches.inside_count > 0)
        else:
            mask = patches[key]
        ids = patches.cell_id[mask]
        use = edges.cell_a.isin(ids) | edges.cell_b.isin(ids)
    return np.isin(group['ids'], edges.edge_id[use])


def _colors(table):
    return np.select([table.second_layer_flag, table.assignment_status.eq('unmatched'),
                      table.assignment_status.eq('assigned')], [FLAGGED, UNMATCHED, ASSIGNED], REFERENCE)


def _lines(lines):
    out = np.full((len(lines), 3, 3), np.nan, np.float32)
    out[:, :2] = lines
    return dict(zip('xyz', out.reshape(-1, 3).T))


def _raised(record, points, offset=.17):
    ids = record['tree'].query(points)[1]
    return points+offset*record['normals'][ids]


def _nucleus_points(record, table, offset=.17):
    xyz = _raised(record, table[['x','y','z']].to_numpy(), offset)
    text = [f'<b>{v.cell_id}</b> · row {v.source_row}<br>{v.depth_status} · {v.depth_ratio:.2f}×'
            f'<br>{v.assignment_status} · inside {v.containing_patch}<br>Depth {v.projection_um:.2f} µm'
            f' · shift {v.surface_move_um:.2f} µm' for v in table.itertuples()]
    return dict(**dict(zip('xyz', xyz.T.astype(np.float32))),
                customdata=table.index.to_numpy(np.int32), text=text)


def _marker_data(record, group, ids, color):
    table = group['nuclei'].iloc[ids]
    marker = dict(size=3.6, symbol=np.where(table.second_layer_flag, 'diamond', 'circle').tolist(),
                  line=dict(color='#132237', width=1), showscale=False)
    if color == 'status':
        marker['color'] = _colors(table).tolist()
    else:
        limit = {'projection_um': 18., 'depth_ratio': 2.5, 'surface_move_um': 5.}[color]
        marker.update(color=table[color].fillna(0.).to_numpy(np.float32), colorscale='Plasma',
                      cmin=0., cmax=limit)
    return dict(**_nucleus_points(record, table), marker=marker)


def _focus(record, case):
    kind, i = case
    groups = record['groups']
    if kind == 'n':
        row = groups[14]['nuclei'].iloc[i]
        return row[['ref_x','ref_y','ref_z']].to_numpy(float)
    if kind == 'p':
        row = _latest(record)['patches'].set_index('cell_id').loc[i]
        return row[['x','y','z']].to_numpy(float)
    if kind == 's':
        row = groups[14]['patches'].set_index('cell_id').loc[record['splits'].loc[i].parent]
        return row[['x','y','z']].to_numpy(float)
    affected = list(map(int, record['edits'].loc[i].affected.split(',')))
    p = groups[16]['patches']
    return p.loc[p.cell_id.isin(affected), ['x','y','z']].mean().to_numpy()


def local_view(record, modes, case, highlight='vacant', radius=16., *, layout='constrained'):
    """Common orthographic view of the same neighborhood in both checkpoints."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    center = _focus(record, case)
    normal = record['normals'][record['tree'].query(center)[1]]
    axes = _basis(normal)
    mesh = record['mesh']
    d = mesh.v-center
    keep = (np.sum(d*d, axis=1) < (radius*1.6)**2) & (record['normals']@normal > .35)
    faces = mesh.f[keep[mesh.f].all(axis=1)]
    ids, triangles = np.unique(faces, return_inverse=True)
    uv = d[ids]@axes
    lo, hi = record['color_limits']
    fig, panels = plt.subplots(1, 2, figsize=(10.5, 5.15), layout=layout)
    for ax, stage in zip(panels, modes):
        group = record['groups'][stage]
        field = record['fields']['optimized']['equalized'][ids]
        ax.set_facecolor('#b6bdc7')
        ax.tripcolor(*uv.T, triangles.reshape(-1,3), np.ma.masked_invalid(field),
                     shading='gouraud', cmap='viridis', vmin=lo, vmax=hi)
        lines = group['segments']-center
        near = np.linalg.norm(lines[:,0], axis=1) < radius*1.6
        if highlight != 'off':
            mark = _highlight(group, highlight)
            for mask, color, width in [(near, 'white', 1.), (near & mark, ACCENTS[highlight], 2.2)]:
                ax.add_collection(LineCollection(lines[mask]@axes, colors=color, linewidths=width))
        table = group['nuclei']
        delta = table[['x','y','z']].to_numpy()-center
        local = np.linalg.norm(delta, axis=1) < radius*1.55
        points = delta@axes
        ref = (table[['ref_x','ref_y','ref_z']].to_numpy()-center)@axes
        ax.add_collection(LineCollection(np.stack((ref[local],points[local]), axis=1),
                                         colors='#fff7d5', linewidths=1.5))
        for flag, symbol in ((False,'o'), (True,'D')):
            use = local & (table.second_layer_flag == flag)
            ax.scatter(*points[use].T, c=_colors(table[use]), marker=symbol, s=48,
                       edgecolor='#0e1e33', lw=.9, zorder=4)
        if case[0] == 'n':
            ax.scatter(*points[case[1]], marker='o', s=158, facecolor='none',
                       edgecolor='white', lw=1.6, zorder=5)
        for row in group['patches'].itertuples():
            vec = np.array([row.x, row.y, row.z])-center
            x,y = vec@axes
            if np.linalg.norm(vec) <= radius*1.35 and abs(x)<.92*radius and abs(y)<.89*radius:
                # Put the patch ID on the less crowded side of the center.
                offsets = np.array([.094, -.094])*radius
                positions = np.column_stack(([x,x], y+offsets))
                clearance = np.linalg.norm(positions[:,None]-points[local],axis=2).min(axis=1, initial=np.inf)
                location = positions[np.argmax(np.minimum(clearance,.099*radius))]
                ax.annotate(str(row.cell_id), location, ha='center', va='center',
                            color='white', fontsize=8, clip_on=True,
                            bbox=dict(boxstyle='round,pad=.18', fc='#10213a', alpha=.72, lw=0))
        ax.set(xlim=(-radius,radius), ylim=(-radius,radius), aspect='equal',
               xlabel='µm', title=STAGES[stage])
    return fig


def _detail(record, case):
    kind, i = case
    if kind == 's':
        split = record['splits'].loc[i]
        pair = 'paired' if split.paired else 'single'
        return (f'<b>Patch {split.parent} → {split.parent} and {int(split.child)}</b> · {pair} split'
                f' · sides {split.sides} · initial area {split.area_ratio:.2f}× local scale'
                f' · divider support {split.support:.0%} · local ridge contrast {split.ridge:.3f}')
    if kind == 'e':
        edit = record['edits'].loc[i]
        return (f'<b>{edit.kind}</b> · pass {edit.iteration} · affected patch IDs {edit.affected}'
                f' · gain {edit.gain:.2f} · match change {int(edit.assigned_delta):+d}. '
                'Views show the selected checkpoints including any subsequent edits.')
    if kind == 'p':
        p = _latest(record)['patches'].set_index('cell_id').loc[i]
        return (f'<b>Final patch {i}</b> · {p.sides} sides · q {p.shape_index:.2f} · aspect {p.aspect:.2f}'
                f' · area {p.area_ratio:.2f}× local scale · {p.inside_count} projected nuclei inside')
    n = record['groups'][14]['nuclei'].iloc[i]
    head = (f'<b>{n.cell_id}</b> · source row {n.source_row} · {n.depth_status} · '
            f'{n.projection_um:.2f} µm / {n.neighbor_median_um:.2f} µm = {n.depth_ratio:.2f}×')
    rows = []
    for stage, group in record['groups'].items():
        row = group['nuclei'].iloc[i]
        patch = group['patches'].set_index('cell_id').loc[row.containing_patch]
        rows.append([STAGES[stage], row.containing_patch, row.assignment_status,
                     f'{row.surface_move_um:.2f}', patch.sides, f'{patch.shape_index:.2f}',
                     int(patch.ordinary_inside), int(patch.flagged_inside)])
    columns = ['Stage', 'Inside', 'Status', 'Shift (µm)', 'Sides', 'q', 'Unflagged', 'Flagged']
    return head+pd.DataFrame(rows, columns=columns).to_html(index=False, border=0)


def viewer(records, initial_organoid='day4p5_A06_31', review=None):
    """Linked Plotly comparison, case browser and a shared local tangent view."""
    import ipywidgets as w
    import plotly.graph_objects as go
    import matplotlib.pyplot as plt

    def menu(options, value, width):
        return w.Dropdown(options=[(label, k) for k,label in options.items()], value=value,
                          layout={'width': f'{width}px'})
    organoid = menu({n:n.removeprefix('day4p5_') for n in records}, initial_organoid, 122)
    stages = {k: v for k, v in STAGES.items() if k in records[initial_organoid]['groups']}
    defaults = (17, 19) if 19 in stages else (17, 18) if 18 in stages else (14, '14b')
    modes = [menu(stages, k, 195) for k in defaults]
    subset = menu(SUBSETS, 'all', 206)
    edges = menu(EDGES, 'late' if 18 in stages else 'divider', 180)
    color = menu({'status':'Assignment status', 'projection_um':'Depth · 0–18 µm',
                  'depth_ratio':'Ratio · 0–2.5×', 'surface_move_um':'Shift · 0–5 µm'}, 'status', 195)
    shifts = w.Checkbox(value=False, description='Show shifts', indent=False, layout={'width':'119px'})
    cases = {'n':'Shown nuclei', 's':'Early splits', 'e':'Accepted edits', 'p':'Final vacancies'}
    if review is not None:
        cases = {'listed':'Reviewed IDs', 'residual':'Still crowded', 'extra':'Other splits',
                 'dim':'Weak dividers', **cases}
    if 20 in stages:
        cases = {'elongated':'Elongated pairs', 'moves':'Vacancy moves', 'deep':'Flagged moves', **cases}
    browse = menu(cases, 'listed' if review is not None else next(iter(cases)), 174)
    select = w.Dropdown(layout={'width':'310px'})
    prev, nxt = [w.Button(description=k, layout={'width':'78px'}) for k in ('Previous', 'Next')]
    orient = w.Button(description='Face case', layout={'width':'88px'})
    radius = w.IntSlider(min=10, max=26, step=2, value=16, description='Radius (µm)',
                         continuous_update=False, layout={'width':'240px'})
    detail, legend, info = w.HTML(), w.HTML(), w.HTML()
    preview = w.Image(format='png', layout={'max_width':'100%', 'width':'960px'})
    base = plot_projection_pair(records[initial_organoid], *[(m.value,'equalized') for m in modes],
                                panel=_surface)
    base.update_layout(height=550, margin=dict(l=0, r=0, t=40, b=0))
    traces = []
    for side in range(2):
        overlays = {}
        for label, width, tint in [('walls',2,'white'), ('accent',5,'orange'), ('shift',4,'#ffe9b6'),
                                   ('nuclei',0,None), ('focus',0,None)]:
            if width:
                trace = go.Scatter3d(mode='lines', line=dict(width=width, color=tint), hoverinfo='skip')
            elif label == 'nuclei':
                trace = go.Scatter3d(mode='markers', hovertemplate='%{text}<extra></extra>')
            else:
                trace = go.Scatter3d(mode='markers', hoverinfo='skip',
                                     marker=dict(size=8, symbol='circle-open', color='white', line=dict(width=3)))
            overlays[label] = len(base.data)
            base.add_trace(trace, row=1, col=side+1)
        traces.append(overlays)
    fig = go.FigureWidget(base)
    link_surface_cameras(fig)
    state = dict(figure=fig, organoid=organoid, modes=modes, subset=subset, edges=edges, color=color,
                 shifts=shifts, browse=browse, select=select, preview=preview, next=nxt, radius=radius,
                 detail=detail, traces=traces, orient=orient)

    def draw(change=None):
        record = records[organoid.value]
        case = select.value
        point = _focus(record, case) if case else None
        with fig.batch_update():
            for control, idx in zip(modes, traces):
                marker = fig.data[idx['focus']]
                marker.visible = bool(case)
                if case and case[0] == 'n':
                    n = record['groups'][control.value]['nuclei'].iloc[case[1]]
                    point = n[['x','y','z']].to_numpy(float)
                elif case:
                    point = record['mesh'].v[record['tree'].query(point)[1]]
                if case:
                    xyz = _raised(record, point[None])
                    marker.update(**dict(zip('xyz', xyz.T)))
        if not case:
            preview.value = b''
            detail.value = 'No cases in this selection.'
            return
        details = _detail(record, case)
        if case[0] == 'n' and browse.value in ('moves', 'deep'):
            move = record['moves'].set_index('row').loc[case[1]]
            details = (f'<b>Patch {move.source} → {move.target}</b> · {move.length_um:.2f} µm on surface'
                       f' · {move.clearance_um:.2f} µm inside new patch'
                       f' · Bcat contrast {move.endpoint_contrast:.2f}<br>'+details)
        elif case[0] == 'n' and browse.value == 'elongated':
            split = record['elongated'].set_index('row').loc[case[1]]
            note = (f'patch {split.parent} → {split.parent} and {split.child} · '
                    f'wall support {split.support:.0%} · ridge contrast {split.ridge:.3f}'
                    if split.accepted else split.reason)
            details = f'<b>Elongated pair</b> · {split.partner} · {note}<br>'+details
        elif review is not None and case[0] == 'n':
            rows = review[(review.organoid == organoid.value) & (review.row == case[1])]
            if len(rows):
                item = rows.iloc[0]
                message = (f'<b>Stage 17 → {19 if 19 in stages else 18} · patch {item.parent}</b> · {item.before} nuclei → {item.children} patches'
                           f' · occupancy {item.counts} · {item.weak_dividers} weak dividers')
                if item.remaining:
                    message += f' · {item.remaining}'
                details = message+'<br>'+details
        detail.value = details
        panel = local_view(record, [m.value for m in modes], case, edges.value, radius.value)
        with BytesIO() as data:
            panel.savefig(data, format='png', dpi=110)
            preview.value = data.getvalue()
        plt.close(panel)

    def choices(change=None):
        record = records[organoid.value]
        if browse.value == 'n':
            table = record['groups'][14]['nuclei']
            options = [(table.cell_id.iloc[i], ('n', int(i))) for i in state['ids']]
        elif browse.value in ('elongated', 'moves', 'deep'):
            rows = record['elongated'] if browse.value == 'elongated' else record['moves'].sort_values('clearance_um')
            if browse.value == 'deep':
                rows = rows[rows.flagged.astype(bool)]
            options = [(row.cell_id, ('n', int(row.row))) for row in rows.itertuples()]
        elif browse.value in ('listed', 'residual', 'extra', 'dim'):
            rows = review[review.organoid == organoid.value]
            if browse.value == 'listed':
                rows = rows[rows.listed]
            else:
                use = {'residual':rows.listed & (rows.max_inside > 1),
                       'extra':~rows.listed & rows.split, 'dim':rows.weak_dividers > 0}
                rows = rows[use[browse.value]].drop_duplicates('parent')
            options = [(row.cell_id, ('n', int(row.row))) for row in rows.itertuples()]
        elif browse.value == 'p':
            table = _latest(record)['patches']
            options = [(f'Patch {v.cell_id} · q {v.shape_index:.2f}', ('p', v.cell_id))
                       for v in table[table.vacant].sort_values('shape_index', ascending=False).itertuples()]
        elif browse.value == 's':
            options = [(f'Patch {v.parent} · {v.sides} · support {v.support:.0%}', ('s', v.Index))
                       for v in record['splits'].itertuples()]
        else:
            options = [(f'Pass {v.iteration} · {v.kind} · {v.target}', ('e', v.Index))
                       for v in record['edits'].itertuples()]
        previous = select.value
        select.unobserve(draw, names='value')
        try:
            select.options = options
            if options:
                select.value = previous if previous in dict(options).values() else options[0][1]
        finally:
            select.observe(draw, names='value')
        draw()

    def update(change=None):
        record = records[organoid.value]
        pair = [record['groups'][m.value] for m in modes]
        ids = state['ids'] = _subset(pair, subset.value)
        key = edges.value
        replace_surface = change is not None and change['owner'] is organoid
        with fig.batch_update():
            for side,(control, group, idx) in enumerate(zip(modes, pair, traces)):
                if replace_surface:
                    for j, layer in enumerate(_surface(record, control.value, 'equalized', side)[:2]):
                        fig.data[2*side+j].update(layer.to_plotly_json(), overwrite=True)
                fig.layout.annotations[side].text = STAGES[control.value]
                lines = group['raised']
                if not change or replace_surface or change['owner'] in (control, edges):
                    fig.data[idx['walls']].update(**_lines(lines), visible=key!='off')
                    fig.data[idx['accent']].update(**_lines(lines[_highlight(group, key)]),
                                                  line_color=ACCENTS[key])
                fig.data[idx['nuclei']].update(**_marker_data(record, group, ids, color.value), overwrite=True)
                table = group['nuclei'].iloc[ids]
                moved = table[table.shift_um > .1]
                vec = [_raised(record, moved[list(cols)].to_numpy()) for cols in
                       [('ref_x','ref_y','ref_z'), ('x','y','z')]]
                fig.data[idx['shift']].update(**_lines(np.stack(vec, axis=1)), visible=shifts.value)
        legend.value = ('<b>Diamonds</b> mark possible second-layer nuclei. In status colors, gold marks all '
                        'flagged nuclei, cyan an assignment, red an unmatched nucleus and pale blue containment only. '
                        'Other colors run from dark purple to yellow. Gray mesh indicates missing Bcat.')
        info.value = (f'<b>{len(ids)} nuclei shown</b> · {EDGES[key]} · filters use the right panel. '
                      'The close-up always includes nearby nuclei. Numbers label patches.')
        choices()

    def inspect(trace, points, selector):
        if points.point_inds:
            i = int(trace.customdata[points.point_inds[0]])
            browse.value = 'n'
            select.value = ('n', i)

    def step(button):
        if select.options and select.index is not None:
            select.index = (select.index + (1 if button is nxt else -1)) % len(select.options)

    def face_case(button):
        if select.value is None:
            return
        record = records[organoid.value]
        center = _focus(record, select.value)
        normal = record['normals'][record['tree'].query(center)[1]]
        normal = normal / np.linalg.norm(normal)
        up = np.array([0.,0.,1.]) if abs(normal[2]) < .95 else np.array([0.,1.,0.])
        fig.layout.scene.camera = dict(eye=dict(zip('xyz', 1.4*normal)), up=dict(zip('xyz', up)))

    state['inspect'] = inspect
    for idx in traces:
        fig.data[idx['nuclei']].on_click(inspect)
    for control in [organoid, *modes, edges, color, shifts, subset]:
        control.observe(update, names='value')
    select.observe(draw, names='value')
    radius.observe(draw, names='value')
    def change_cases(change):
        if browse.value in ('moves', 'deep'):
            pair, key = (19, 20), 'filled'
        elif browse.value == 'elongated':
            pair, key = (18, 19), 'elongated'
        elif browse.value in ('listed', 'residual', 'extra', 'dim'):
            pair, key = (17, 19 if 19 in stages else 18), 'late'
        else:
            return choices()
        for control, value in zip([*modes, edges], [*pair, key]):
            control.unobserve(update, names='value')
            control.value = value
            control.observe(update, names='value')
        update()

    browse.observe(change_cases, names='value')
    prev.on_click(step)
    nxt.on_click(step)
    orient.on_click(face_case)
    update()
    def row(*children):
        return w.HBox(children, layout={'flex_flow':'row wrap', 'align_items':'center'})
    return w.VBox([row(organoid, *modes, edges), row(subset, color, shifts), legend, fig, info,
                   row(browse, select, prev, nxt, orient, radius), detail, preview]), state


def summary_figure(metrics, sources):
    """Show counts and geometry separately from the joint objective."""
    import matplotlib.pyplot as plt
    fig, panels = plt.subplots(2, 3, figsize=(11.8, 6.2), layout='constrained')
    keys = [('ordinary_unmatched','Unmatched, unflagged'), ('vacant','Unassigned patches'),
            ('near_edge','Nuclei within 0.5 µm of an edge'), ('q90','90th percentile of q'),
            ('shape_alerts','Shape alerts')]
    for (name, data), tint in zip(metrics.groupby('organoid'), ['#007f83','#cc551c','#6655b0']):
        folder = Path(sources[name]['folder'])
        early = pd.read_csv(folder/'14b_summary.csv')
        checkpoints = pd.concat([data,early]).set_index('stage')
        checkpoints = checkpoints.reindex([s for s in STAGES if s in checkpoints.index])
        for ax, (key, title) in zip(panels.flat, keys):
            rows = checkpoints.drop(index=[14,'14b']) if key in ['ordinary_unmatched','vacant'] else checkpoints
            ax.plot(rows.index.map(str), rows[key], 'o-', color=tint, lw=2, ms=5, label=name.removeprefix('day4p5_'))
            ax.set_title(title)
        h = pd.concat([pd.read_csv(folder/f'{k}_history.csv') for k in (16,17)], ignore_index=True)
        ax = panels[1,2]
        ax.plot(np.r_[0.,h.total-h.before.iloc[0]], color=tint, lw=2)
        ax.set_title('Energy change since assignment')
        ax.axvline(4, color='#a9b5c3', lw=.6)
        ax.set_xlabel('Update step · stages 16 and 17')
    for ax in panels.flat:
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y', alpha=.18)
        ax.title.set_fontsize(11)
    fig.legend(*panels[0,0].get_legend_handles_labels(), loc='outside upper center', ncols=3, frameon=False)
    return fig


def _shared_stripes(segments, edge_ids):
    """Split each shared wall into alternating runs, following its fitted curve."""
    parts = [[], []]
    for wall in np.split(segments, np.flatnonzero(np.diff(edge_ids))+1):
        length = np.linalg.norm(wall[:,1]-wall[:,0], axis=1)
        total = length.sum()
        if total <= 0:
            continue
        # A whole number of pairs guarantees both colors even on a short edge.
        width = total / (2 * max(1, round(total / 2.4)))
        start = 0.
        for (a,b), distance in zip(wall, length):
            if distance > 0:
                stop = start + float(distance)
                cuts = np.arange(np.floor(start/width)+1, np.ceil(stop/width))*width
                bounds = np.r_[start, cuts[(cuts > start) & (cuts < stop)], stop]
                points = a + ((bounds-start)/distance)[:,None]*(b-a)
                for i, mid in enumerate((bounds[1:]+bounds[:-1])*.5):
                    parts[int(mid/width) % 2].append(points[i:i+2])
                start = stop
    return [np.asarray(p, np.float32).reshape(-1,2,3) for p in parts]


def _review_borders(group, include_flagged=True):
    """Keep containment and assignment independent when classifying borders."""
    patches, edges = group['patches'], group['edges']
    crowded = (patches.inside_count if include_flagged else patches.ordinary_inside) > 1
    def incident(mask):
        cells = patches.cell_id[mask]
        use = edges.cell_a.isin(cells) | edges.cell_b.isin(cells)
        return np.isin(group['ids'], edges.edge_id[use])

    many, vacant = incident(crowded), incident(patches.vacant)
    shared = many & vacant
    lines = group['raised']
    cyan, pink = _shared_stripes(lines[shared], group['ids'][shared])
    return (lines[~(many | vacant)], np.concatenate([lines[many & ~vacant], cyan]),
            np.concatenate([lines[vacant & ~many], pink]), crowded)


def plot_final_assignments(record, mode='Defects', *, include_flagged=True):
    """Draw the optimized field with the same surface renderer as notebook 07."""
    import plotly.graph_objects as go
    from .bcat_fitting import plot_bcat_nuclei_alignment
    from .nucleus_assignment import PATCH_COLORS

    # Fitted positions are continuous. Use the same two Bcat traces as 07,
    # then add the measured endpoints without snapping them back to vertices.
    figure = plot_bcat_nuclei_alignment(
        record['mesh'], record['fields']['optimized']['equalized'],
        np.empty(0, dtype=int), np.empty(0), color_limits=record['color_limits'])
    figure.update_layout(width=None, autosize=True, height=740,
                         margin=dict(l=4,r=124,t=48,b=8), uirevision='final-bcat',
                         scene=dict(uirevision='final-bcat', camera=dict(eye=dict(x=-.35,y=-1.18,z=1.13))),
                         legend=dict(orientation='h', x=0, y=1.06, font=dict(size=12)))
    figure.layout.title = None
    figure.data[0].colorbar.update(title='Bcat intensity', y=.76, len=.44, thickness=14)
    group = _latest(record)
    p, n = group['patches'], group['nuclei']
    regular, multiple, vacant, crowded = _review_borders(group, include_flagged)
    show = mode != 'Bcat only'
    full = mode == 'All assignments'
    for lines, label, key, width, visible in [
            (regular, 'Other boundaries', 'Fitted boundaries', 1.4, full),
            (multiple, 'Multiple nuclei', 'Unresolved excess', 4.5, show),
            (vacant, 'No assigned nucleus', 'Empty patches', 4.5, show)]:
        figure.add_trace(go.Scatter3d(**_lines(lines), name=label, mode='lines',
            visible=visible, line=dict(color=PATCH_COLORS[key], width=width), hoverinfo='skip'))

    # The defect view retains the assigned partner inside a crowded polygon.
    shown = n.valid & (include_flagged | ~n.second_layer_flag)
    matched = n.assigned_patch >= 0
    context = n.containing_patch.isin(p.cell_id[crowded])
    for mask, label, size, visible in [
            (matched & ~context, 'Other assigned', 3., full),
            (matched & context, 'Assigned in crowded patch', 3.5, show),
            (~matched, 'Unassigned', 6., show)]:
        table = n[shown & mask]
        marker = dict(size=size, color=table.projection_um.to_numpy(np.float32), coloraxis='coloraxis',
                      line=dict(color='white' if label=='Unassigned' else '#202020', width=1.2))
        figure.add_trace(go.Scatter3d(**_nucleus_points(record, table, .45),
            marker=marker, name=label, mode='markers', visible=visible,
            showlegend=label=='Unassigned', hovertemplate='%{text}<extra></extra>'))
    figure.update_layout(coloraxis=dict(colorscale='Reds', cmin=0, cmax=20, showscale=show,
        colorbar=dict(title='Depth (µm)', x=1.01, y=.24, len=.42, thickness=14)))

    # As in 07, give a patch with no assigned nucleus a hover target of its own.
    empty = p[p.vacant]
    xyz = _raised(record, empty[['x','y','z']].to_numpy(), .35)
    figure.add_trace(go.Scatter3d(**dict(zip('xyz', xyz.T)), mode='markers',
        name='Vacant patches', visible=show, showlegend=False,
        marker=dict(size=4, symbol='square-open', color=PATCH_COLORS['Empty patches']),
        text=[f'<b>Patch {v.cell_id}</b> · no assignment<br>{v.inside_count} inside · '
              f'{v.sides} sides · area {v.area_ratio:.2f}× local scale' for v in empty.itertuples()],
        hovertemplate='%{text}<extra></extra>'))
    return figure


def assignment_viewer(records, initial_organoid='day4p5_A06_61'):
    """Notebook 07 style viewer focused on the final unresolved assignments."""
    from copy import deepcopy
    import ipywidgets as w
    import plotly.graph_objects as go

    organoid = w.Dropdown(options=[(n.removeprefix('day4p5_'),n) for n in records],
                          value=initial_organoid, layout={'width':'128px'})
    mode = w.ToggleButtons(options=['Defects', 'All assignments', 'Bcat only'])
    include = w.Checkbox(value=True, description='Include depth flags', indent=False,
                         layout={'width':'175px'})

    def render():
        return plot_final_assignments(records[organoid.value], mode.value, include_flagged=include.value)

    figure = go.FigureWidget(render())

    def update(change):
        new = render()
        layout = new.layout.to_plotly_json()
        layout['scene']['camera'] = deepcopy(figure.layout.scene.camera.to_plotly_json())
        with figure.batch_update():
            for old, trace in zip(figure.data, new.data):
                old.update(trace.to_plotly_json(), overwrite=True)
            figure.update_layout(layout)
        include.disabled = mode.value == 'Bcat only'

    for control in (organoid, mode, include):
        control.observe(update, names='value')
    controls = w.HBox([organoid,mode,include], layout={'flex_flow':'row wrap'})
    return w.VBox([controls,figure]), dict(figure=figure, organoid=organoid, mode=mode, include=include)


def save_split_review(records, review, path):
    """Export two registered views in the supplied nucleus order."""
    pages = []
    for item in review.loc[review.listed].itertuples():
        subtitle = (f'Parent {item.parent}   ·   {item.before} nuclei, {item.flagged} flagged'
                    f'   ·   {item.children} patches   ·   Nuclei per patch  {item.counts}'
                    f'   ·   Weak dividers  {item.weak_dividers}')
        pages.append((records[item.organoid], item, 17, 'late', 20. if item.before > 4 else 14., subtitle))
    _save_comparisons(pages, path)


def save_final_review(records, path):
    """Show the automatic splits first, then each selected vacancy move."""
    pages = []
    for record in records.values():
        for item in record['elongated'].itertuples():
            subtitle = (f'Elongated pair   ·   Parent {item.parent}   ·   Children {item.parent}, {item.child}'
                        f'   ·   Wall support {item.support:.0%}   ·   Ridge contrast {item.ridge:.3f}'
                        if item.accepted else item.reason)
            pages.append((record, item, 18, 'elongated', 13., subtitle))
    for record in records.values():
        for item in record['moves'].sort_values(['flagged', 'clearance_um']).itertuples():
            flag = 'Depth flagged' if item.flagged else 'Unflagged'
            subtitle = (f'{flag}   ·   Patch {item.source} → {item.target}   ·   Travel {item.length_um:.2f} µm'
                        f'   ·   Clearance {item.clearance_um:.2f} µm   ·   Depth {item.depth_um:.2f} µm'
                        f'   ·   Bcat {item.endpoint_contrast:.2f}')
            pages.append((record, item, 19, 'filled', 13., subtitle))
    _save_comparisons(pages, path)


def _save_comparisons(pages, path):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path, metadata={'Title': 'Bcat boundary and assignment review'}) as pdf:
        for page, (record, item, stage, key, radius, subtitle) in enumerate(pages, 1):
            end = 19 if stage == 17 and 19 in record['groups'] else stage+1
            fig = local_view(record, [stage, end], ('n', item.row), key, radius, layout='none')
            fig.set_size_inches(11., 6.7)
            fig.subplots_adjust(left=.06, bottom=.15, right=.985, top=.84, wspace=.16)
            for ax, title in zip(fig.axes, (f'Before  ·  stage {stage}', f'After  ·  stage {end}')):
                ax.collections[0].set_rasterized(True)
                ax.set_title(title, fontsize=11)
            fig.text(.055, .947, item.cell_id.removeprefix('day4p5_'), fontsize=17, weight='bold')
            fig.text(.96, .95, f'{page} / {len(pages)}', ha='right', color='#425565')
            fig.text(.055, .903, subtitle, fontsize=11)
            highlight = 'filled patches' if key == 'filled' else 'new dividers'
            fig.text(.055, .055, f'Orange lines show {highlight}. The white ring marks the reviewed nucleus.'
                     ' Numbers are patch IDs.', fontsize=10)
            fig.text(.055, .025, 'Cyan circles are assigned, red circles are unmatched.'
                     ' Gold diamonds denote depth flags regardless of assignment.', fontsize=10)
            pdf.savefig(fig, dpi=145)
            plt.close(fig)
