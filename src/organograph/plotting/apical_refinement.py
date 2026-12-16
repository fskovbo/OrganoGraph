"""Compare apical maps at a fixed camera and inspect full-wall Bcat paths."""
import igl
import numpy as np

from .apical import plot_apical
from .fluorescence import surface_display_limits


STAGES = {'24 · Original': 'baseline', '1 · Adaptive band': 'adaptive',
          '2 · Joint tracking': 'joint', '3 · Adjusted mesh': 'mesh',
          '1 + 2 · Band and tracking': 'joint_adaptive', '1 + 3 · Band and mesh': 'mesh_adaptive',
          '2 + 3 · Tracking and mesh': 'mesh_joint', '1 + 2 + 3 · Combined': 'combined'}
MAPS = {'Bcat': 'bcat', 'Start (µm)': 'start', 'Width (µm)': 'width',
        'Mesh shift (µm)': 'shift', 'Sheet evidence': 'trust'}


def _registered(rec, moved):
    """Reuse the notebook 24 triangle and barycentric coordinates, for display only."""
    r, data = rec['selected'], rec['dense']
    pos = r['xyz']
    v = data['vertices'] if moved else rec['vertices']
    if moved:
        f = rec['faces'][r['face']]
        weights = igl.barycentric_coordinates(pos, *rec['vertices'][f].transpose(1,0,2))
        pos = np.einsum('ij,ijk->ik', weights, v[f])
    return dict(rec, sample_xyz=data['aligned_xyz' if moved else 'sample_xyz'],
                sample_faces=data['sample_faces'], projected_xyz=pos, vertices=v,
                face=r['face'], distance_um=r['distance_um'])


def plot_refinement(rec, *, stage='combined', field='bcat', filtered=True,
                    gain=True, nuclei='off', paths=False):
    """Use one color scale per specimen and gain setting across all projections."""
    import plotly.graph_objects as go
    data = rec['dense']
    moved = stage.startswith('mesh') or stage == 'combined'
    view = _registered(rec, moved)
    neck = rec['selected']['neck']
    use = {'off':np.zeros_like(neck), 'neck':neck, 'all':np.ones_like(neck)}[nuclei]
    if field == 'bcat':
        prefix = 'view_' if gain else 'mean_'
        x = data[prefix+stage+('_filtered' if filtered else '')]
        lo, hi = surface_display_limits(data[prefix+'baseline_filtered'])
        label, cmap = ('Processed Bcat' if gain else 'Bcat'), 'Viridis'
    else:
        x = data[field+'_'+stage] if field in ('start','width') else data[field]
        label = next(k for k,v in MAPS.items() if v == field)
        lo, hi, cmap = {'start':(0.,3.5,'Cividis'), 'width':(1.,4.,'Plasma'),
                        'shift':(-.7,.7,'RdBu_r'), 'trust':(0.,1.,'Viridis')}[field]
    fig = plot_apical(view, band=dict(equalized=x), use=use, size=3.)
    fig.data[0].update(cmin=lo, cmax=hi, name=label, colorscale=cmap, colorbar_title=label,
                       hovertemplate=label+' %{intensity:.2f}<extra></extra>')
    for key, color, name in [('initial','#ff9e47','Before'),('fitted','#37efc6','Fitted')]:
        lines = np.empty((0,3))
        text = []
        if paths:
            with np.load(rec['refinement']/'wall.npz') as z:
                valid = np.flatnonzero(z['accepted'])
                ids = np.random.default_rng(42).choice(valid, min(80,len(valid)), replace=False)
                tracks = z[key][ids]
                lines = np.pad(tracks, ((0,0),(0,1),(0,0)), constant_values=np.nan).reshape(-1,3)
                text = np.repeat(z['ids'][ids].astype(str), tracks.shape[1]+1)
        fig.add_trace(go.Scatter3d(x=lines[:,0], y=lines[:,1], z=lines[:,2], mode='lines',
                       line=dict(color=color, width=3), text=text, name=name, visible=paths,
                       hovertemplate=name+' · track %{text}<extra></extra>'))
    span = np.ptp(view['vertices'],axis=0)
    zoom = np.clip(span.max()/span.min()/1.45, 1., 1.35)
    fig.update_layout(scene_camera_eye=dict(x=.54*zoom, y=-.82*zoom, z=-1.52*zoom))
    return fig


def refinement_widget(records, basal_meshes, *, initial=None):
    """Toggle matched pairs, the projection stages and overlays without changing the camera."""
    import ipywidgets as w
    import plotly.graph_objects as go

    def choice(values, initial, width):
        return w.Dropdown(options=list(values.items()), value=initial, layout={'width':f'{width}px'})
    def check(label, width, value=False):
        return w.Checkbox(value=value, description=label, indent=False, layout={'width':f'{width}px'})
    name = choice({k.split('day4p5_')[-1]:k for k in records}, initial or next(iter(records)),120)
    stage = choice(STAGES,'combined',218)
    field = choice(MAPS,'bcat',167)
    nuclei = choice({'Hide nuclei':'off','All nuclei':'all','Neck nuclei':'neck'},'off',145)
    gain, filtered = check('Local gain',108,True), check('Ridge filter',110,True)
    paths, basal = check('Wall paths',110), check('Basal mesh',115)
    opacity = w.FloatSlider(value=.12, min=.03, max=.65, step=.01, description='Opacity',
                            readout_format='.0%', continuous_update=False, layout={'width':'230px'})
    quick = w.Button(description='Compare with 24',layout={'width':'160px'})
    last = ['combined']
    status = w.HTML()
    def build():
        gain.disabled = filtered.disabled = field.value != 'bcat'
        view = plot_refinement(records[name.value], stage=stage.value, field=field.value,
                               nuclei=nuclei.value, paths=paths.value, gain=gain.value, filtered=filtered.value)
        detail = f"{name.label} · {stage.label} · {field.label}"
        if field.value in ('shift','trust'):
            detail += ' · adjustment from original to fitted mesh'
        if nuclei.value != 'off':
            detail += f" · {len(view.data[2].x)} registered markers from 24"
        if paths.value:
            detail += ' · orange before · green fitted'
        status.value = detail
        return view
    fig = go.FigureWidget(build())
    fig.add_trace(go.Mesh3d(name='Basal mesh', color='#6994bc', opacity=opacity.value,
                             visible=basal.value, hoverinfo='skip', showscale=False))
    outer = fig.data[-1]
    def shell():
        v, f = basal_meshes[name.value]
        outer.update(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2])
        for key,x in zip(('xaxis','yaxis','zaxis'),v.T):
            pad = .03*np.ptp(x)
            fig.layout.scene[key].update(range=[x.min()-pad,x.max()+pad], autorange=False)
    def redraw(event):
        if stage.value != 'baseline':
            last[0] = stage.value
        quick.description = 'Return to stage' if stage.value == 'baseline' else 'Compare with 24'
        view = build()
        with fig.batch_update():
            for old, new in zip(fig.data,view.data):
                old.update(new.to_plotly_json(),overwrite=True)
            if event['owner'] is name:
                shell()
    shell()
    quick.on_click(lambda _: setattr(stage,'value',last[0] if stage.value == 'baseline' else 'baseline'))
    for control in (name,stage,field,nuclei,gain,filtered,paths):
        control.observe(redraw,names='value')
    basal.observe(lambda event: outer.update(visible=event['new']),names='value')
    opacity.observe(lambda event: outer.update(opacity=event['new']),names='value')
    def row(*children):
        return w.HBox(children,layout={'flex_flow':'row wrap'})
    panel = w.VBox([row(name,stage,field,quick), row(gain,filtered,nuclei,paths,basal,opacity),status,fig])
    return panel, dict(figure=fig, name=name, stage=stage, field=field, nuclei=nuclei, gain=gain,
                       filtered=filtered, paths=paths, basal=basal, opacity=opacity, quick=quick, status=status)


def section_widget(records, controls):
    """Click a full-wall trajectory and inspect its central line in the original TIFF."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display
    from .apical_nuclei import raw_sections

    name = controls['name']
    index = w.IntText(description='Track', layout={'width':'180px'},continuous_update=False)
    angle = w.IntSlider(min=0,max=180,step=15,description='Angle (°)',continuous_update=False)
    near = w.Button(description='Typical shift')
    far = w.Button(description='Large shift')
    out = w.Output()

    def draw(event=None):
        rec = records[name.value]
        with out, np.load(rec['refinement']/'wall.npz') as z:
            out.clear_output(wait=True)
            match = np.flatnonzero((z['ids'] == index.value) & z['accepted'])
            if not len(match):
                print('Choose a completed wall path or select a typical shift.')
                return
            paths = [z[k][match[0]].astype(float) for k in ('initial','fitted')]
            shift = np.max(np.linalg.norm(paths[0]-paths[1],axis=1))
            title = f"{name.label}   ·   Track {index.value}   ·   Maximum shift {shift:.2f} µm"
            fig = raw_sections(rec,paths,['Initial','Joint fit'],['#ff9747','#39dfba'],title,angle.value)
            display(fig)
            plt.close(fig)

    def choose(q):
        with np.load(records[name.value]['refinement']/'wall.npz') as z:
            valid = np.flatnonzero(z['accepted'])
            if not len(valid):
                draw()
                return
            delta = z['initial'][valid]-z['fitted'][valid]
            maximum = np.linalg.norm(delta,axis=2).max(axis=1)
            target = int(z['ids'][valid[np.argmin(abs(maximum-np.percentile(maximum,q)))]])
        if index.value != target:
            index.value = target
        else:
            draw()

    def click(trace, points, state):
        if points.point_inds:
            index.value = int(trace.text[points.point_inds[0]])
    for line in controls['figure'].data[4:6]:
        line.on_click(click)
    near.on_click(lambda _: choose(50))
    far.on_click(lambda _: choose(90))
    name.observe(lambda _: choose(50),names='value')
    index.observe(draw,names='value')
    angle.observe(draw,names='value')
    choose(50)
    return w.VBox([w.HBox([index,near,far,angle],layout={'flex_flow':'row wrap'}),out])

