"""Linked inspection of independent nucleus projections on a common Bcat mesh."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .adaptive import _panel, plot_projection_pair
from .binarization import link_surface_cameras


METHODS = {'raw':'Original', 'texture':'06 · Texture', 'translation':'Shallow translation',
           'affine':'Shallow affine', 'depth_translation':'Layered translation',
           'depth_affine':'Layered affine'}
COLORS = {'projection_um':('Projection (µm)',20.), 'shift_um':('Shift (µm)',4.),
          'confidence':('Confidence',1.), 'return_um':('Return error (µm)',1.5),
          'clearance_um':('Clearance (µm)',4.)}


def load_records(sources, methods=METHODS):
    records = {}
    for name, info in sources.items():
        with np.load(info['reference']) as z:
            mesh = SimpleNamespace(v=z['vertices_xyz_um'], f=z['faces'])
            normals = z['normals_xyz']
        with np.load(info['field']) as z:
            field = dict(mean=z['mean'], equalized=z['equalized'])
        with np.load(info['polygon_file']) as z:
            segments = z['final_segments']
            lift = normals[mesh.f[z['final_segment_faces']]].mean(axis=1)
            lines = np.concatenate((segments+.04*lift[:,None,:],
                                    np.full((len(segments),1,3),np.nan)),axis=1)
        table = pd.read_csv(info['table'])
        groups = {k:t.loc[t.valid].reset_index(drop=True) for k,t in table.groupby('method')}
        for k in methods:
            if not groups[k].cell_id.equals(groups['raw'].cell_id):
                raise ValueError(f'Unmatched nucleus IDs for {name} and {k}')
        records[name] = dict(mesh=mesh, fields={'optimized':field}, color_limits=info['color_limits'],
                             normals=normals, groups=groups, table=table, edges=lines.reshape(-1,3),
                             methods=methods)
    return records


def _surface(record, mode, field, side):
    base, missing, scene = _panel(record,'optimized',field,side,methods={'optimized':'Bcat'})
    base.update(name=record.get('methods',METHODS)[mode],showscale=False,hoverinfo='skip',hovertemplate=None,
                text=None,customdata=None)
    missing.update(hoverinfo='skip',hovertemplate=None)
    return base,missing,scene


def _xyz(points):
    return dict(zip('xyz',points.astype(np.float32).T))


def _marks(record, method, selection, color, size, arrows, scale, reference='raw'):
    import plotly.graph_objects as go
    raw = record['groups'][reference].loc[selection]
    tab = record['groups'][method].loc[selection]
    start = raw[['x','y','z']].to_numpy(copy=True)
    end = tab[['x','y','z']].to_numpy(copy=True)
    n = record['normals'][tab.vertex.to_numpy()]
    moved = np.linalg.norm(end-start,axis=1)>1.e-6
    start += .08*record['normals'][raw.vertex.to_numpy()]
    end += .08*n
    a,b = start[moved],end[moved]
    # White rings mark the source. Arrowheads and lines use lifted chords for display.
    delta = b-a
    cross = np.cross(n[moved],delta)
    t = np.minimum(.35,.65/np.linalg.norm(delta,axis=1).clip(.01))[:,None]
    lines = np.stack((a,b,b-t*(delta+.5*cross),b,b-t*(delta-.5*cross),
                      np.full_like(a,np.nan)),axis=1).reshape(-1,3)
    line = go.Scatter3d(**_xyz(lines),mode='lines',line=dict(color='#ff48ac',width=4),
                        hoverinfo='skip',visible=arrows)
    rings = go.Scatter3d(**_xyz(a),mode='markers',marker=dict(symbol='circle-open',
                         size=size+1,color='#ffffff'),hoverinfo='skip',visible=arrows)
    label,high = record.get('colors',COLORS)[color]
    values = tab[color].to_numpy(float)
    colorscale = [[0,'#999da1'],[.047,'#999da1'],[.048,'#fff6dc'],[.38,'#ffa453'],
                  [.70,'#f03857'],[1,'#a7046e']]
    marker = dict(size=size, color=np.nan_to_num(values,nan=-.05*high), colorscale=colorscale,
                  cmin=-.05*high, cmax=high, line=dict(width=.7,color='#21142e'),showscale=scale,
                  colorbar=dict(x=1.01,thickness=12,len=.68,title=label,tickvals=np.linspace(0,high,5)))
    def number(x):
        return f'{x:.2f}' if np.isfinite(x) else '—'
    title = record.get('methods',METHODS)[method]
    def diagnostic(r):
        if hasattr(r,'crossing'):
            return (f'<br>Contrast {number(r.contrast)} · Crossing {number(r.crossing)}'
                    f'<br>Radial support {number(r.radial_support)} · Wall support {number(r.wall_support)}')
        return f'<br>Confidence {number(r.confidence)} · Return {number(r.return_um)} µm'
    labels = [f'<b>{r.cell_id}</b> · {title}<br>{r.reason}'
              f'<br>Projection {r.projection_um:.2f} µm · Shift {r.shift_um:.2f} µm'
              f'<br>Normal depth {r.depth_um:.2f} µm · Target {number(r.target_um)} µm'
              + diagnostic(r) +
              f'<br>Patch {r.patch} · Clearance {r.clearance_um:.2f} µm'
              + ('<br>Outside layer centers' if r.outside_flow else '') for r in tab.itertuples()]
    points = go.Scatter3d(**_xyz(end),mode='markers',marker=marker,text=labels,
                          customdata=tab.index.to_numpy(np.int32),hovertemplate='%{text}<extra></extra>')
    return line,rings,points


def motion_viewer(records, initial_organoid='day4p5_A06_31', *, pair=('raw','depth_affine'),
                  extra_filters=None, detail_columns=None, compare_left=False):
    """Both panels always use the same nucleus IDs, camera, Bcat and marker scales."""
    import ipywidgets as w
    import plotly.graph_objects as go
    first = records[initial_organoid]
    methods = first.get('methods',METHODS)
    colors = first.get('colors',COLORS)
    extra_filters = extra_filters or {}
    organoid = w.Dropdown(options=list(records),value=initial_organoid,layout={'width':'185px'})
    modes = [w.Dropdown(options=[(v,k) for k,v in methods.items()],value=method,
                        description=desc,style={'description_width':'40px'},layout={'width':'220px'})
             for desc,method in zip(('Left','Right'),pair)]
    color = w.Dropdown(options=[(v[0],k) for k,v in colors.items()],layout={'width':'164px'})
    subset = w.Dropdown(options=[('All nuclei','all'),*[(v[0],k) for k,v in extra_filters.items()],
                                 ('Either moved','moved'),('Different patch','patch'),
                                 ('Different by ≥ 1 µm','different'),('Close pairs','pairs'),
                                 ('Outside flow range','outside')],layout={'width':'178px'})
    size = w.FloatSlider(min=1.,max=7.,value=3.5,step=.5,description='Size',continuous_update=False,
                         style={'description_width':'32px'},layout={'width':'161px'})
    arrows = w.Checkbox(value=True,description='Show shifts',indent=False,layout={'width':'110px'})
    edges = w.Checkbox(value=False,description='05 polygons',indent=False,layout={'width':'115px'})
    reset = w.Button(description='Reset',layout={'width':'74px'})
    count, detail = w.HTML(),w.HTML()
    selected = w.IntText(value=-1)
    base = plot_projection_pair(first,*[(m.value,'equalized') for m in modes],panel=_surface)
    base.update_layout(height=575,margin=dict(l=5,r=95,t=46,b=5))
    camera = base.layout.scene.camera.to_plotly_json()
    for side,menu in enumerate(modes):
        mask = np.ones(len(first['groups']['raw']),bool)
        for trace in _marks(first,menu.value,mask,color.value,size.value,True,side==1):
            base.add_trace(trace,row=1,col=side+1)
    for side in range(2):
        base.add_trace(go.Scatter3d(**_xyz(first['edges']),mode='lines',line=dict(color='white',width=2),
                                    visible=False,hoverinfo='skip'),row=1,col=side+1)
    fig = go.FigureWidget(base)
    link_surface_cameras(fig)

    def update(change=None):
        record = records[organoid.value]
        left,right = [record['groups'][m.value] for m in modes]
        distance = np.linalg.norm((left[['x','y','z']]-right[['x','y','z']]).values,axis=1)
        filters = dict(all=np.ones(len(left),bool), moved=(left.shift_um+right.shift_um)>0.,
                    patch=left.patch!=right.patch, different=distance>=1.,
                    pairs=left.close_pair|right.close_pair, outside=left.outside_flow)
        mask = (extra_filters[subset.value][1](left,right) if subset.value in extra_filters
                else filters[subset.value])
        count.value = (f'<b>{mask.sum()} / {len(mask)}</b> nuclei · {sum(left.patch!=right.patch)} '
                       f'different patches · {sum(distance>=1.)} differ by ≥ 1 µm')
        with fig.batch_update():
            for side, menu in enumerate(modes):
                if change and change['owner'] is organoid:
                    for j,t in enumerate(_surface(record,menu.value,'equalized',side)[:2]):
                        fig.data[2*side+j].update(t.to_plotly_json(),overwrite=True)
                    fig.data[10+side].update(**_xyz(record['edges']))
                    detail.value = ''
                fig.data[10+side].visible = edges.value
                reference = modes[0].value if compare_left else 'raw'
                traces = _marks(record,menu.value,mask,color.value,size.value,arrows.value,side==1,reference)
                for j,t in enumerate(traces):
                    fig.data[4+3*side+j].update(t.to_plotly_json(),overwrite=True)
                fig.layout.annotations[side].text = methods[menu.value]

    def inspect(trace,points,state):
        if not points.point_inds:
            return
        selected.value = int(trace.customdata[points.point_inds[0]])

    def describe(change):
        i = change['new']
        if i<0:
            detail.value = ''
            return
        values = records[organoid.value]['groups']
        table = pd.DataFrame({label:values[k].iloc[i] for k,label in methods.items()}).T
        columns = detail_columns or ['shift_um','confidence','return_um','sensitivity_um','contrast','clearance_um','patch','reason']
        detail.value = (f'<b>{table.cell_id.iloc[0]}</b>'+table[columns].infer_objects().round(3)
                        .to_html(na_rep='—',border=0))

    def orient(button):
        with fig.batch_update():
            fig.layout.scene.camera = camera
            fig.layout.scene2.camera = camera

    reset.on_click(orient)
    selected.observe(describe,names='value')
    organoid.observe(lambda change:setattr(selected,'value',-1),names='value')
    for trace in (fig.data[6],fig.data[9]):
        trace.on_click(inspect)
    for control in [organoid,*modes,color,size,arrows,edges,subset]:
        control.observe(update,names='value')
    update()
    controls = w.Box([organoid,*modes,reset],layout={'flex_flow':'row wrap'})
    filters = w.Box([color,subset,size,arrows,edges],layout={'flex_flow':'row wrap'})
    ui = w.VBox([controls,filters,count,fig,detail])
    return ui,dict(figure=fig,organoid=organoid,modes=modes,subset=subset,color=color,size=size,
                   arrows=arrows,edges=edges,reset=reset,detail=detail,inspect=inspect,selected=selected)


def comparison_plot(metrics):
    """Show shifts against the original projection in the natural units of each metric."""
    import matplotlib.pyplot as plt
    methods = list(METHODS)[1:]
    measures = [('single','Single-nucleus patches','count'),
                ('on_membrane_pct','Bright Bcat at nuclei','percentage points'),
                ('clearance_um','Membrane clearance','µm'),
                ('close_pairs','Close pairs','count')]
    fig,axes = plt.subplots(1,len(measures),figsize=(12,3.8),layout='constrained')
    for col,(ax,(key,title,unit)) in enumerate(zip(axes,measures)):
        ax.axvline(0,color='#8996a9',lw=1,ls='--')
        for k, (name, group) in enumerate(metrics.groupby('organoid')):
            by_method = group.set_index('method')[key]
            change = by_method.loc[methods]-by_method.loc['raw']
            ax.scatter(change,np.arange(len(methods))+.19*(k-1),s=32,color=['#007d80','#cb561b','#6655b0'][k],
                       label=name.removeprefix('day4p5_'))
        ax.set_title(title,fontsize=10)
        ax.set_xlabel('Change ('+unit+')',fontsize=9)
        ax.set_yticks(np.arange(len(methods)),[METHODS[m] for m in methods] if col==0 else [])
        ax.invert_yaxis()
        ax.grid(axis='y',alpha=.15)
        ax.tick_params(axis='y',length=0)
        ax.spines[['top','right','left']].set_visible(False)
        ax.margins(x=.12,y=.13)
    axes[1].legend(ncol=3,loc='lower center',bbox_to_anchor=(1.,1.15),frameon=False)
    return fig
