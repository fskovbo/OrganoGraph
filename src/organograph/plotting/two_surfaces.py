"""Linked reviews of fixed apical projections, basal matches and possible layer pairs."""
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from ..projection.membrane_tracking import _basis
from ..segmentation import cell_layers
from . import apical_polygons as ap
from .bcat_fitting import plot_bcat_nuclei_alignment
from .fluorescence import surface_display_limits


def _markers(rec):
    import igl
    if '_dots' not in rec:
        v, f = np.asarray(rec['sample_xyz'], float), rec['sample_faces']
        xyz = rec['projected_xyz'].copy()
        ok = np.isfinite(xyz).all(axis=1)
        nearest = cKDTree(v).query(xyz[ok])[1]
        xyz[ok] += .22*igl.per_vertex_normals(v, f)[nearest]
        rec['_dots'] = xyz
    return rec['_dots']


def _new_edges(rec):
    if 'added' not in rec['edges']:
        return np.zeros(len(rec['segments']), bool)
    return rec['edges'].added.to_numpy()[rec['segment_edge']]


def mesh(record, side='apical', before=False, group='all', borders='all'):
    """One color scale per side. Marker filters always use the final review cohort."""
    import plotly.graph_objects as go
    rec = record[side+('_before' if before else '')]
    v, f = rec['sample_xyz'], rec['sample_faces']
    fig = plot_bcat_nuclei_alignment(SimpleNamespace(v=v, f=f), rec['view_joint_filtered'],
                                     np.empty(0, int), [])
    fig.data[0].colorbar.title = 'Bcat'
    ap._lines(fig, rec, False, 'all' if borders == 'new' else borders)
    if borders == 'new':
        for trace in fig.data[2:]:
            trace.line.update(color='#28233c', width=1.5)
    show = _new_edges(rec) & (borders == 'new')
    weak = rec['edges'].weak.to_numpy()[rec['segment_edge']]
    for mask, label, color in [(show & weak, 'Inferred divider','#ff643d'),
                               (show & ~weak, 'Ridge-supported divider','#55edff')]:
        segments = rec['segments'][mask]
        tri = v[f[rec['segment_faces'][mask]]]
        normal = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
        segments = segments + .15*cell_layers.unit(normal)[:, None]
        lines = np.pad(segments, ((0,0),(0,1),(0,0)), constant_values=np.nan).reshape(-1,3)
        fig.add_trace(go.Scatter3d(x=lines[:,0], y=lines[:,1], z=lines[:,2], mode='lines',
                      line=dict(width=5,color=color), name=label, hovertemplate=label+'<extra></extra>'))
    t = record['basal']['nuclei']
    current = record['basal_before' if before else 'basal']['nuclei']
    assigned = current.assigned_patch
    ac = t.apical_before if before else t.apical_patch
    likely, possible = t.layer_evidence == 'likely pair', t.layer_evidence == 'possible pair'
    use = dict(all=np.ones(len(t),bool), recovered=t.recovered | t.moved_um.gt(0),
               likely=likely, pairs=likely | possible, unresolved=t.assigned_patch.lt(0),
               none=np.zeros(len(t),bool))[group]
    use &= np.isfinite(rec['projected_xyz']).all(axis=1)
    ids = np.flatnonzero(use)
    dots = _markers(rec)[ids]
    depth = t.projection_um if side == 'basal' else record['apical']['nuclei'].distance_um
    tip = []
    for i in ids:
        b = str(assigned[i]) if assigned[i] >= 0 else 'unassigned'
        a = str(ac[i]) if ac[i] >= 0 else 'no unique hit'
        note = t.layer_evidence[i]
        if isinstance(t.partner_id[i], str):
            note += f" · {t.pair_role[i]}<br>Partner {t.partner_id[i]}"
        if t.recovered[i]:
            note += '<br>Proposed · '+t.method[i]
        tip.append(f'Basal {b} · Apical {a}<br>{note}')
    rim = np.select([t.recovered, likely, possible, assigned < 0],
                    ['#52ff99','#ff66c9','#ad93ff','#ffffff'], default='#221935')
    size = np.select([t.recovered, likely | possible, assigned < 0], [6.,4.5,5.], default=2.7)
    marker = dict(color=np.asarray(depth)[ids], colorscale='YlOrRd', cmin=0.,
                  cmax=20. if side=='basal' else 30., size=size[ids], showscale=bool(len(ids)),
                  colorbar=dict(title='Distance (µm)',x=1.01,y=.25,len=.44,thickness=15),
                  line=dict(color=rim[ids],width=1.4))
    fig.add_trace(go.Scatter3d(x=dots[:,0], y=dots[:,1], z=dots[:,2], mode='markers',
                  marker=marker, text=t.cell_id.iloc[ids].to_list(), customdata=tip, name='Nuclei',
                  hovertemplate='%{text}<br>%{marker.color:.2f} µm<br>%{customdata}<extra></extra>'))
    fig.update_layout(title=None, showlegend=False, width=None, height=735, autosize=True,
                      margin=dict(l=0, r=145, t=5, b=5), uirevision='paired',
                      scene=dict(aspectmode='data', uirevision='paired',
                                 camera=dict(eye=dict(x=.75, y=-1.15, z=-2.05))))
    return fig


def mesh_widget(records, initial=None):
    import ipywidgets as w
    import plotly.graph_objects as go

    name = w.Dropdown(options=[(k.split('day4p5_')[-1],k) for k in records],
                      value=initial or next(iter(records)),layout={'width':'125px'})
    side = w.ToggleButtons(options=[('Apical','apical'),('Basal','basal')])
    before = w.Checkbox(value=False, description='Before', indent=False, layout={'width':'95px'})
    group = w.Dropdown(options=[('All nuclei','all'),('Basal changes','recovered'),
                               ('Still unassigned on basal side','unresolved'),('All layer pairs','pairs'),
                               ('Likely pairs','likely'),('Hide nuclei','none')], layout={'width':'237px'})
    borders = w.Dropdown(options=[('New walls','new'),('Occupancy','all'),('Conflicts','conflicts'),
                                  ('Hide borders','off')],layout={'width':'155px'})
    status = w.HTML()
    def build():
        view = mesh(records[name.value], side.value, before.value, group.value, borders.value)
        status.value = (f'<b>{name.label} · {side.label}</b> · '
                        f'{"Before" if before.value else "After"} · {len(view.data[-1].x)} visible endpoints')
        return view
    figure = go.FigureWidget(build())
    def change(event):
        new = build()
        with figure.batch_update():
            for i,(old, updated) in enumerate(zip(figure.data, new.data)):
                if i < 2 and event['owner'] not in (name,side):
                    continue
                old.update(updated.to_plotly_json(), overwrite=True)
    for control in (name, side, before, group, borders):
        control.observe(change, names='value')
    row = w.HBox([name,side,before,borders,group],layout={'flex_flow':'row wrap'})
    return w.VBox([row,status,figure]), dict(name=name, side=side, before=before, group=group,
                                            borders=borders, figure=figure)



def comparison(record, side, index, *, patch=False, previous_fit=None):
    """Same connected neighborhood and contrast in each of the three panels."""
    import igl
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    old, new = record[side+'_before'], record[side]
    v, f = np.asarray(old['sample_xyz'],float), old['sample_faces']
    if '_geometry' not in old:
        old['_geometry'] = (v[f].mean(axis=1), igl.per_face_normals(v,f),
                            igl.triangle_triangle_adjacency(f)[0])
    centers, normals, neighbors = old['_geometry']
    if side == 'apical':
        fi = np.flatnonzero(old['face_patch'] == index)
        mid = centers[fi].mean(axis=0)
        anchor = fi[np.argmin(np.linalg.norm(centers[fi]-mid,axis=1))]
        radius = max(7., 1.15*np.linalg.norm(centers[fi]-centers[anchor],axis=1).max())
        title = f'Apical patch {index}'
        selected = old['direct'].patch_id.to_numpy() == index
    elif patch:
        edges = old['edges']
        select = (edges.cell_a==index)|(edges.cell_b==index)
        endpoints = np.unique(edges.loc[select,['corner_a','corner_b']])
        points = old['corners'][np.isin(old['corner_ids'],endpoints)]
        anchor = np.argmin(np.linalg.norm(centers-points.mean(axis=0),axis=1))
        radius = max(11., 1.65*np.linalg.norm(points-centers[anchor],axis=1).max())
        title = f'Basal patch {index} · {record["registration"].label}'
        selected = old['nuclei'].containing_patch.eq(index).to_numpy()
    else:
        origin = old['projected_xyz'][index]
        anchor = np.argmin(np.linalg.norm(centers-origin,axis=1))
        radius = 13.
        title = f"Basal · {old['cell_id'][index]} · {new['nuclei'].method[index]}"
        selected = np.arange(len(old['cell_id'])) == index
    origin, normal = centers[anchor], normals[anchor]
    axes = _basis(normal[None])[0].T
    allowed = (normals@normal > .18) & (np.linalg.norm(centers-origin,axis=1) < 1.65*radius)
    keep = np.zeros(len(f),bool)
    keep[anchor] = True
    stack = [anchor]
    while stack:
        for j in neighbors[stack.pop()]:
            if j >= 0 and allowed[j] and not keep[j]:
                keep[j] = True
                stack.append(j)
    values = old['view_joint_filtered']
    ids, triangles = np.unique(f[keep & np.isfinite(values[f]).all(axis=1)], return_inverse=True)
    lo, hi = surface_display_limits(values[ids] if len(ids) else values)
    fig, panels = plt.subplots(1,3,figsize=(12,4.35),layout='constrained')
    labels = ['Bcat','Before','After'] if previous_fit is None else ['Bcat','Previous fit','Revised fit']
    for ax, label, rec in zip(panels, labels, [None,old if previous_fit is None else previous_fit,new]):
        ax.set(aspect='equal', xlim=(-radius,radius), ylim=(-radius,radius), title=label,
               xticks=[], yticks=[], facecolor='#e0e6ea')
        if len(ids):
            ax.tripcolor(*((v[ids]-origin)@axes).T, triangles.reshape(-1,3), values[ids],
                         shading='gouraud', cmap='viridis', vmin=lo, vmax=hi)
        if rec is None:
            ax.plot([-radius+1,-radius+4],[-radius+1]*2,lw=3,color='white')
            ax.text(-radius+2.5,-radius+1.4,'3 µm',ha='center',color='white',backgroundcolor='#18192d99')
            continue
        near = keep[rec['segment_faces']]
        added = _new_edges(rec)
        if patch:
            added = np.zeros_like(added)
            if rec is not old:
                previous = {(e.corner_a,e.corner_b) for e in old['edges'].itertuples()}
                added = np.array([(e.corner_a,e.corner_b) not in previous
                                  for e in rec['edges'].itertuples()])[rec['segment_edge']]
        weak = rec['edges'].weak.to_numpy()[rec['segment_edge']]
        for mask, color, width in [(near & ~added,'#19152c',1.), (near & added & weak,'#ff643d',2.4),
                                   (near & added & ~weak,'#55edff',2.4)]:
            ax.add_collection(LineCollection((rec['segments'][mask]-origin)@axes,colors=color,linewidths=width))
        xyz = rec['projected_xyz']
        valid = np.isfinite(xyz).all(axis=1)
        valid[valid] = keep[cKDTree(centers).query(xyz[valid])[1]]
        ax.scatter(*((xyz[valid]-origin)@axes).T, c=np.where(selected[valid],'#ffc350','white'),
                   s=np.where(selected[valid],56,20), edgecolors='#19152c', linewidths=.9, zorder=4)
    fig.suptitle(title)
    return fig


def section(volume, record, pair, angle=0.):
    """Physical Bcat slice through the nuclear centers, plus the 17-ray test."""
    import matplotlib.pyplot as plt
    a, b = record['apical']['nuclei_xyz'][[pair.outer, pair.inner]].astype(float)
    length = np.linalg.norm(b-a)
    direction = (b-a)/length
    rad = np.deg2rad(angle)
    across = np.array([np.cos(rad),np.sin(rad)]) @ _basis(direction[None])[0]
    x, y = np.linspace(-4.,length+4.,240), np.linspace(-6.,6.,160)
    xyz = a + x[None,:,None]*direction + y[:,None,None]*across
    voxels = (xyz-volume['origin_xyz'])/volume['spacing_zyx'][::-1]
    image = map_coordinates(volume['image'],np.moveaxis(voxels[...,::-1],-1,0),order=1,
                            output=float,cval=np.nan)
    values = cell_layers.profiles(volume,a[None],b[None])[0]
    fig,(ax,plot) = plt.subplots(1,2,figsize=(10.5,3.8),layout='constrained')
    lo,hi = np.nanpercentile(image,[2,99.5])
    ax.imshow(image,origin='lower',extent=(x[0],x[-1],-6,6),cmap='magma',vmin=lo,vmax=hi)
    ax.scatter([0,length],[0,0],s=75,c=['#47dfff','#6bff99'],edgecolors='#15152b')
    ax.set(title='Bcat through both nuclei',xlabel='Distance along pair (µm)',ylabel='Across (µm)')
    dist = np.linspace(0,length,len(values))
    plot.plot(dist,values,color='#bac5cb',alpha=.5,lw=.8)
    plot.plot(dist,np.nanmedian(values,axis=1),color='#006960',lw=2.)
    plot.set(xlabel='Distance along pair (µm)',ylabel='Raw Bcat',title='17 parallel profiles and median')
    tier = 'Likely' if pair.likely else 'Possible'
    fig.suptitle(f'{tier} · {pair.outer_id} → {pair.inner_id} · {pair.disc_support:.0%} ray support')
    return fig


def inspect_widget(records, controls, examples, load_volume):
    """One case selector for the review list, basal changes and linked layer pairs."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display

    name = controls['name']
    mode = w.Dropdown(options=[('Reviewed apical patches','examples'),('All apical splits','splits'),
                               ('Basal recoveries','basal'),('Layer pairs','pairs')], layout={'width':'230px'})
    case = w.Dropdown(layout={'width':'375px'})
    angle = w.IntSlider(description='Angle',min=0,max=180,step=15,continuous_update=False)
    output = w.Output()
    volumes = {}
    busy = [False]

    def draw(event=None):
        if busy[0] or case.value is None:
            return
        r = records[name.value]
        if mode.value == 'pairs':
            if name.value not in volumes:
                volumes[name.value] = load_volume(name.value)
            fig = section(volumes[name.value], r, r['apical']['pairs'].loc[case.value], angle.value)
        else:
            fig = comparison(r, 'basal' if mode.value == 'basal' else 'apical', case.value)
        with output:
            output.clear_output(wait=True)
            display(fig)
        plt.close(fig)

    def options(event=None):
        r = records[name.value]
        t, a = r['basal']['nuclei'], r['apical']
        angle.disabled = mode.value != 'pairs'
        if mode.value == 'pairs':
            q = a['pairs'].query('best').sort_values(['likely','score'], ascending=False)
            choices = [(f"{'Likely' if row.likely else 'Possible'} · {row.outer_id.split('_')[-1]} → "
                        f"{row.inner_id.split('_')[-1]} · {row.disc_support:.0%} support",row.Index)
                       for row in q.itertuples()]
        elif mode.value == 'basal':
            choices = [(f'{row.cell_id} · {row.method}',row.Index) for row in t[t.recovered].itertuples()]
        else:
            q = a['splits']
            ids = examples.get(name.value, []) if mode.value == 'examples' else q.root[q.accepted].unique()
            choices = []
            for i in ids:
                edits = q[q.root == i]
                count = edits.accepted.sum()
                if len(edits):
                    label = f'{count+1} children' if count else edits.reason.iloc[0]
                    choices.append((f'Patch {i} · {label}', i))
        busy[0] = True
        case.options = choices
        case.index = 0 if choices else None
        busy[0] = False
        output.clear_output(wait=False)
        draw()

    options()
    for control in (name, mode):
        control.observe(options,names='value')
    case.observe(draw,names='value')
    angle.observe(draw,names='value')
    return w.VBox([w.HBox([mode,case,angle],layout={'flex_flow':'row wrap'}),output]), (mode,case,angle)


_PAIR_COLORS = {'Likely': '#ff389e', 'Possible': '#45eaff'}


def _basal_background(record):
    """Draw final assignments. An unmatched occupant does not fill a vacancy."""
    rec = record['basal']
    fig = plot_bcat_nuclei_alignment(SimpleNamespace(v=rec['sample_xyz'], f=rec['sample_faces']),
                                     rec['view_joint_filtered'], np.empty(0, int), [])
    fig.data[0].colorbar.title = 'Basal Bcat'
    ap._lines(fig, rec, False, 'assignments')
    # On a shared edge draw a white center inside the orange outline.
    shared = next(tr for tr in fig.data if tr.name == 'Empty / multiple')
    fig.add_trace(dict(shared.to_plotly_json(), name='Shared center'))
    fig.update_layout(title=None, showlegend=False, width=None, height=735, autosize=True,
                      margin=dict(l=0, r=145, t=5, b=5), scene=dict(aspectmode='data'))
    return fig


def _basal_borders(traces, borders, vacancies, multiple):
    for trace in traces:
        shared = trace.name == 'Empty / multiple'
        if trace.name == 'Shared center':
            trace.visible = bool(len(trace.x)) and vacancies and multiple
            trace.line.update(color='#ffffff', width=2.2)
            continue
        vacant = vacancies and (trace.name == 'Empty' or shared)
        crowded = multiple and (trace.name == 'Multiple' or shared)
        trace.visible = bool(len(trace.x)) and (borders or vacant or crowded)
        if vacant:
            trace.line.update(color='#ffae42', width=6.5 if crowded else 3.8)
        elif crowded:
            trace.line.update(color='#ffffff', width=3.5)
        else:
            trace.line.update(color='#19142f', width=1.8)


def _pair_overlays(record, pairs, context, focused):
    import plotly.graph_objects as go
    rec = record['basal']
    t = rec['nuclei']
    dots = _markers(rec)
    assigned = t.assigned_patch.to_numpy()
    depth = t.projection_um.to_numpy()

    def label(i):
        patch = f'patch {assigned[i]}' if assigned[i] >= 0 else 'unassigned'
        note = f'<br>Recovered · {t.method[i]}' if t.recovered[i] else ''
        if t.second_layer_flag[i]:
            note += '<br>Depth flag retained'
        if 'deferred' in t:
            if t.deferred[i]:
                note += '<br>Deferred · 3D track beyond 20 µm'
            if not t.original_valid[i]:
                note += '<br>Outside the original cutoff'
            if t.use_volume[i] and isinstance(t.volume_flag[i], str) and t.volume_flag[i]:
                note += f'<br>3D sheet evidence · {t.volume_flag[i]}'
        if 'assignment_change' in t and t.assignment_change[i]:
            note += f'<br>Assignment {t.assignment_change[i]} relative to notebook 28'
        return f'{t.cell_id[i]} · {depth[i]:.2f} µm<br>Basal {patch}{note}'

    visible = np.isfinite(dots).all(axis=1)
    if context == 'unassigned':
        visible &= assigned < 0
    elif context == 'deep':
        visible &= t.deferred.to_numpy() | ~t.original_valid.to_numpy()
    elif context == 'edits':
        visible &= t.method.str.startswith(('3D ', 'Deferred ')).to_numpy()
    elif context in ('gained','lost'):
        visible &= t.assignment_change.eq(context).to_numpy()
    elif context == 'none':
        visible[:] = False
    visible[pairs[['outer','inner']].to_numpy(int).ravel()] = False
    ids = np.flatnonzero(visible)
    rim = np.select([t.recovered, assigned < 0], ['#56ff76', '#ffffff'], default='#21182c')
    size = np.select([t.recovered, assigned < 0], [9., 7.5], default=4.8)
    marker = dict(color=depth[ids], colorscale='YlOrRd', cmin=0., cmax=20., size=size[ids],
                  showscale=bool(len(ids)), line=dict(color=rim[ids], width=1.2),
                  colorbar=dict(title='Depth (µm)',x=1.01,y=.25,len=.44,thickness=15))
    yield go.Scatter3d(**dict(zip('xyz', dots[ids].T)), mode='markers', name='Other nuclei',
                       text=[label(i) for i in ids], hovertemplate='%{text}<extra></extra>', marker=marker)
    for tier, color in _PAIR_COLORS.items():
        subset = pairs[pairs.likely == (tier == 'Likely')]
        a, b = subset.outer.to_numpy(int), subset.inner.to_numpy(int)
        # Lift the connector away from the surface only for display.
        u = np.linspace(0., 1., 12)[None, :, None]
        lift = cell_layers.unit((dots[a]-rec['projected_xyz'][a]) + (dots[b]-rec['projected_xyz'][b]))
        arc = (1-u)*dots[a,None] + u*dots[b,None] + .65*np.sin(np.pi*u)*lift[:,None]
        path = np.pad(arc, ((0,0),(0,1),(0,0)), constant_values=np.nan).reshape(-1,3)
        yield go.Scatter3d(**dict(zip('xyz',path.T)), mode='lines', name=tier+' links',
                           line=dict(width=5,color=color), hoverinfo='skip')
        for role, symbol, rows, others in [('Basal-facing','circle',a,b), ('Apical-facing','diamond',b,a)]:
            tips = [f'<b>{tier} pair · {role}</b><br>{label(i)}<br>Partner · {label(j)}'
                    for i,j in zip(rows,others)]
            marker = dict(symbol=symbol, color=color, size=(15. if focused else 9.)+2*(assigned[rows]<0),
                          line=dict(width=2., color=np.where(assigned[rows]<0,'#ffffff','#241432')))
            yield go.Scatter3d(**dict(zip('xyz',dots[rows].T)), mode='markers', name=tier+' '+role,
                               marker=marker, text=tips, customdata=subset.index.to_numpy(int),
                               hovertemplate='%{text}<extra></extra>')


def _pair_camera(fig, rec, pair):
    if pair is None:
        # Start on the face with the greatest concentration of flagged pairs.
        paired = rec['nuclei'].pair_role.eq('basal-facing').to_numpy()
        normal = (_markers(rec)[paired]-rec['projected_xyz'][paired]).sum(axis=0)
        eye = 1.9*cell_layers.unit(normal) if np.linalg.norm(normal) > .01 else np.array([-.35,-1.18,1.13])
        up = np.eye(3)[np.argmin(abs(eye))]
        bounds = [None]*3
    else:
        ids = [pair.outer, pair.inner]
        xyz = rec['projected_xyz'][ids]
        direction = cell_layers.unit((_markers(rec)[ids]-xyz).mean(axis=0))
        eye = 1.65*direction
        up = np.eye(3)[np.argmin(abs(direction))]
        bounds = [(x-17.,x+17.) for x in xyz.mean(axis=0)]
    scene = fig.layout.scene
    for axis, limits in zip((scene.xaxis,scene.yaxis,scene.zaxis),bounds):
        axis.update(autorange=limits is None, range=limits)
    scene.camera = dict(eye=dict(zip('xyz',eye)), up=dict(zip('xyz',up)), center=dict(x=0,y=0,z=0))


def basal_pairs_widget(records, initial=None):
    """Explore the final basal owners and both members of each selected layer pair."""
    import ipywidgets as w
    import plotly.graph_objects as go

    name = w.Dropdown(options=[(k.split('day4p5_')[-1],k) for k in records],
                      value=initial or next(iter(records)),layout={'width':'120px'})
    tier = w.Dropdown(options=['All pairs','Likely','Possible','No flags'],layout={'width':'145px'})
    focus = w.Dropdown(layout={'width':'285px'})
    reset = w.Button(description='Overview',layout={'width':'110px'})
    context = w.Dropdown(options=[('All nuclei','all'),('Pairs + unassigned','unassigned'),
                                  ('Pairs only','none')],layout={'width':'185px'})
    if 'deferred' in records[name.value]['basal']['nuclei']:
        context.options = [*context.options, ('Pairs + cutoff cases','deep'), ('Pairs + 3D edits','edits')]
    if 'assignment_change' in records[name.value]['basal']['nuclei']:
        context.options = [*context.options, ('Pairs + gained','gained'), ('Pairs + lost','lost')]
    borders = w.Checkbox(value=True, description='Patch borders',indent=False,layout={'width':'140px'})
    vacancies = w.Checkbox(value=True,description='Vacant patches',indent=False,layout={'width':'155px'})
    multiple = w.Checkbox(value=True,description='Multi-occupied patches',indent=False,layout={'width':'210px'})
    status = w.HTML()
    fig = go.FigureWidget(_basal_background(records[name.value]))
    first = len(fig.data)
    state = {}

    def redraw(event=None):
        if state.get('busy'):
            return
        record = records[name.value]
        rec = record['basal']
        t = rec['nuclei']
        selected = state['pairs']
        pair = None
        if focus.value is not None:
            selected = selected.loc[[focus.value]]
            pair = selected.iloc[0]
        overlays = list(_pair_overlays(record, selected, context.value, pair is not None))
        with fig.batch_update():
            if 'record' in state and state['record'] is not record:
                for dst, src in zip(fig.data, _basal_background(record).data):
                    dst.update(src.to_plotly_json(), overwrite=True)
            _basal_borders(fig.data[2:first], borders.value, vacancies.value, multiple.value)
            if len(fig.data) == first:
                fig.add_traces(overlays)
            else:
                for dst, src in zip(fig.data[first:], overlays):
                    dst.update(src.to_plotly_json(), overwrite=True)
            if state.get('name') != name.value or state.get('focus') != focus.value:
                _pair_camera(fig, rec, pair)
        state.update(name=name.value, focus=focus.value, record=record)
        reset.disabled = pair is None
        if pair is None:
            status.value = (f'<b>{name.label}</b> · {len(selected)} pairs highlighted · '
                            f'{(t.assigned_patch >= 0).sum()} assigned · {(t.assigned_patch < 0).sum()} unassigned '
                            f'({(~t.valid).sum()} without a basal projection)<br>'
                            f'{rec["patches"].vacant.sum()} vacant patches · '
                            f'{(rec["patches"].occupancy > 1).sum()} multi-occupied patches')
            if 'assignment_change' in t:
                status.value += (f'<br>Assignments relative to notebook 28 · '
                                 f'{t.assignment_change.eq("gained").sum()} gained · '
                                 f'{t.assignment_change.eq("lost").sum()} lost')
        else:
            def describe(i):
                owner = t.assigned_patch[i]
                match = f'patch {owner}' if owner >= 0 else 'unassigned'
                return f'{t.cell_id[i]} · {match} · {t.projection_um[i]:.2f} µm'
            status.value = (f'<b>● Basal-facing</b> {describe(pair.outer)} &nbsp; '
                            f'<b>◆ Apical-facing</b> {describe(pair.inner)}<br>'
                            f'Bcat ray support {pair.disc_support:.0%} · depth ratio {pair.depth_ratio:.2f}×')

    def options(event=None):
        table = records[name.value]['apical']['pairs']
        q = table[table.best].sort_values(['likely','score'], ascending=False)
        if tier.value in _PAIR_COLORS:
            q = q[q.likely == (tier.value=='Likely')]
        elif tier.value == 'No flags':
            q = q.iloc[:0]
        state.update(busy=True, pairs=q)
        focus.options = [('Choose a pair to zoom',None)] + [
            (f"{'Likely' if p.likely else 'Possible'} · {p.outer_id.split('_')[-1]} → {p.inner_id.split('_')[-1]}",
             p.Index) for p in q.itertuples()]
        focus.index = 0
        focus.disabled = not len(q)
        state['busy'] = False
        redraw()

    def click(trace, points, selector):
        if points.point_inds:
            focus.value = int(trace.customdata[points.point_inds[0]])

    def refresh(updated):
        nonlocal records
        records = updated
        options()

    options()
    for trace in fig.data[first+1:]:
        if trace.mode == 'markers':
            trace.on_click(click)
    for control in (name, tier):
        control.observe(options,names='value')
    for control in (focus, context, borders, vacancies, multiple):
        control.observe(redraw,names='value')
    reset.on_click(lambda _:setattr(focus,'index',0))
    legend = w.HTML('<b style="color:#e33189">━ Likely</b> &nbsp; <b style="color:#00aaca">━ Possible</b>'
                    ' &nbsp; ● Basal-facing &nbsp; ◆ Apical-facing &nbsp; ○ White rim · unassigned'
                    '<br>Orange outline · vacant &nbsp; White outline · multiple projected nuclei')
    def row(*children):
        return w.HBox(children, layout={'flex_flow':'row wrap'})
    panel = w.VBox([row(name,tier,focus,reset),row(context,borders,vacancies,multiple),legend,status,fig])
    return panel, dict(figure=fig, name=name, tier=tier, focus=focus, context=context,
                       borders=borders, vacancies=vacancies, multiple=multiple, reset=reset, status=status,
                       refresh=refresh)

