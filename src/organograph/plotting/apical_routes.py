"""Inspect competing nucleus trajectories on a fixed apical surface."""
import numpy as np
from scipy.spatial import cKDTree

from .apical import plot_apical, _markers
from .apical_nuclei import raw_sections
from .fluorescence import surface_display_limits


METHODS = {'Notebook 24':'previous', 'Joint assignment':'competition', 'With coverage checks':'guarded'}
GROUPS = {'All nuclei':'all', 'Neck and nearby villus':'near', 'Changed':'moved',
          'Changed near neck':'moves', 'Shifts over 4 µm':'large', 'Close after':'close',
          'Hide nuclei':'off'}


def plot_routes(rec, *, method='guarded', group='all', field='joint', compare=False,
                paths=False, empty=False, focus='', size=3.):
    """Keep the nucleus cohort fixed when toggling between before and after."""
    import plotly.graph_objects as go
    r, old, final = (rec['nucleus_paths'][k] for k in (method,'previous','guarded'))
    near, moved = final['region'] > 0, final['moved']
    use = dict(all=np.ones_like(moved), near=near, moved=moved, moves=near&moved,
               large=final['change_um'] > 4., close=final['gap_um'] < 1.8,
               off=np.zeros_like(moved))[group]
    if focus.strip():
        use = np.array([s.split('_')[-1] == focus.strip().split('_')[-1] for s in rec['cell_id']])
    view = dict(rec, projected_xyz=r['xyz'], face=r['face'], distance_um=r['distance_um'])
    fig = plot_apical(view, band=dict(equalized=rec['maps'][field]), use=use, size=size)
    fig.data[0].update(colorbar_title='Apical Bcat')
    colors = np.where(moved[use], '#fdfbf4', '#261427')
    tip = [f"From 24 · {r['change_um'][i]:.2f} µm<br>Nearest nucleus · {r['gap_um'][i]:.2f} µm"
           + (f"<br>Neck region {r['region'][i]}" if near[i] else '')
           + ('<br>Check long shift' if r['change_um'][i] > 4. else '')
           + ('<br>'+r['reason'][i] if r['reason'][i] != 'hit' else '') for i in np.flatnonzero(use)]
    fig.data[2].update(customdata=tip, marker_line_color=colors, marker_line_width=.85)
    if paths:
        path = r['path'][use]
        xyz = np.pad(path, ((0,0),(0,1),(0,0)),constant_values=np.nan).reshape(-1,3)
        fig.data[3].update(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2], mode='lines', visible=len(xyz)>0,
                           text=np.repeat(rec['cell_id'][use],path.shape[1]+1))
    show = use & r['moved'] & compare
    start = _markers(rec,show,old['xyz'],old['face'])
    end = _markers(rec,show,r['xyz'],r['face'])
    links = np.stack((start,end,np.full_like(end,np.nan)),axis=1).reshape(-1,3)
    fig.add_trace(go.Scatter3d(x=links[:,0],y=links[:,1],z=links[:,2],mode='lines+markers',
                  marker=dict(color='#4ee8f5',size=np.tile([3.,0.,0.],len(start))),
                  line=dict(color='#4ee8f5',width=3),text=np.repeat(rec['cell_id'][show],3),
                  visible=bool(len(start)),name='Previous',hovertemplate='%{text} · 24<extra></extra>'))
    missing = rec['seeds'][r['uncovered']]
    v = rec['sample_xyz'][missing]
    if len(v):
        import igl
        v = v+.30*igl.per_vertex_normals(rec['sample_xyz'],rec['sample_faces'])[missing]
    fig.add_trace(go.Scatter3d(x=v[:,0],y=v[:,1],z=v[:,2],mode='markers',visible=empty,
                  marker=dict(symbol='diamond',color='#fa66d9',size=3.,line=dict(color='#35183c',width=1.)),
                  name='Uncovered',text=missing.astype(str),
                  hovertemplate='Uncovered candidate · site %{text}<extra></extra>'))
    return fig


def route_widget(records, basal_meshes, *, initial=None):
    """Compare trajectories in one rotatable view with the same camera and Bcat map."""
    import ipywidgets as w
    import plotly.graph_objects as go

    def choice(values, selected, width):
        return w.Dropdown(options=list(values.items()), value=selected, layout={'width':f'{width}px'})
    def check(title, width):
        return w.Checkbox(value=False, description=title, indent=False, layout={'width':f'{width}px'})
    name = choice({k.split('day4p5_')[-1]:k for k in records}, initial or next(iter(records)),120)
    method = choice(METHODS,'guarded',195)
    group = choice(GROUPS,'all',195)
    field = choice({'25 · Joint Bcat':'joint','24 · Bcat':'baseline'},'joint',155)
    compare, paths = check('Overlay 24',115),check('Paths',78)
    empty, basal = check('Uncovered',115),check('Basal mesh',115)
    size = w.FloatSlider(value=3.,min=1.,max=6.,step=.5,description='Point size',
                         continuous_update=False,layout={'width':'210px'})
    focus = w.Text(placeholder='Isolate cell ID',continuous_update=False,layout={'width':'125px'})
    quick = w.Button(description='Compare with 24',layout={'width':'160px'})
    status = w.HTML()
    last = ['guarded']

    def build():
        compare.disabled = method.value == 'previous'
        fig = plot_routes(records[name.value], method=method.value, group=group.value, field=field.value,
                          compare=compare.value,paths=paths.value,empty=empty.value,focus=focus.value,size=size.value)
        detail = f"{name.label} · {method.label} · {len(fig.data[2].x)} nuclei · white rim for final changes"
        if compare.value and not compare.disabled:
            detail += ' · cyan from 24'
        if empty.value:
            detail += f" · {len(fig.data[5].x)} pink candidates without nearby nuclei"
        status.value = detail
        return fig

    fig = go.FigureWidget(build())
    fig.add_trace(go.Mesh3d(name='Basal mesh',color='#6994bc',opacity=.11,visible=False,
                             hoverinfo='skip',showscale=False))
    outer = fig.data[-1]
    def shell():
        v,f = basal_meshes[name.value]
        outer.update(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2],meta=name.value)
        for key,x in zip(('xaxis','yaxis','zaxis'),v.T):
            pad = .03*np.ptp(x)
            fig.layout.scene[key].update(range=[x.min()-pad,x.max()+pad],autorange=False)

    def redraw(event):
        if event['owner'] is name and focus.value:
            focus.value = ''
            return
        if method.value != 'previous':
            last[0] = method.value
        quick.description = 'Return to result' if method.value == 'previous' else 'Compare with 24'
        updated = build()
        with fig.batch_update():
            for i,(before,after) in enumerate(zip(fig.data,updated.data)):
                if i < 2 and outer.meta == name.value and event['owner'] is not field:
                    continue
                before.update(after.to_plotly_json(),overwrite=True)
            if outer.meta != name.value:
                shell()
    shell()
    quick.on_click(lambda _:setattr(method,'value',last[0] if method.value == 'previous' else 'previous'))
    for control in (name,method,group,field,compare,paths,empty,focus):
        control.observe(redraw,names='value')
    basal.observe(lambda event:outer.update(visible=event['new']),names='value')
    size.observe(lambda event:fig.data[2].marker.update(size=event['new']),names='value')
    def row(*children):
        return w.HBox(children,layout={'flex_flow':'row wrap'})
    panel = w.VBox([row(name,method,group,field,quick),row(compare,paths,empty,basal,size,focus),status,fig])
    return panel, dict(figure=fig,name=name,method=method,group=group,field=field,compare=compare,paths=paths,
                       empty=empty,basal=basal,focus=focus,quick=quick,status=status)


def local_comparison(rec, index, *, method='guarded', field='joint', radius=11.):
    """Two tangent-plane views of the same connected neighborhood."""
    import igl
    import matplotlib.pyplot as plt
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse import coo_matrix
    from ..projection.membrane_tracking import _basis

    before, after = (rec['nucleus_paths'][k] for k in ('previous',method))
    v,f = rec['sample_xyz'],rec['sample_faces']
    tree = cKDTree(v)
    center = tree.query(after['xyz'][index])[1]
    normal = igl.per_vertex_normals(v,f)
    axes = _basis(normal[center,None])[0].T
    a,b = igl.edges(f).T
    graph = coo_matrix((np.linalg.norm(v[a]-v[b],axis=1),(a,b)),shape=(len(v),len(v))).tocsr()
    dist = dijkstra(graph,indices=center,directed=False,limit=1.8*radius)
    keep = (dist < 1.8*radius) & (normal @ normal[center] > .18)
    triangles = f[keep[f].all(axis=1)]
    values = rec['maps'][field]
    triangles = triangles[np.isfinite(values[triangles]).all(axis=1)]
    x,y = ((v-v[center]) @ axes).T
    lo,hi = surface_display_limits(values)
    fig,panels = plt.subplots(1,2,figsize=(10.,5.2),layout='constrained')
    for ax,r,title in zip(panels,(before,after),('Notebook 24', 'With coverage checks' if method == 'guarded'
                                                     else 'Joint assignment')):
        ax.set_facecolor('#eceff1')
        ax.tripcolor(x,y,triangles,np.nan_to_num(values),shading='gouraud',cmap='viridis',vmin=lo,vmax=hi)
        selected = keep[tree.query(r['xyz'])[1]]
        px,py = ((r['xyz']-v[center]) @ axes).T
        ax.scatter(px[selected],py[selected],s=22,c='white',linewidths=.9,edgecolors='#241631')
        if selected[index]:
            ax.scatter(px[index],py[index],s=70,c='#ff9038',linewidths=1.2,edgecolors='#241631')
        holes = rec['seeds'][r['uncovered']]
        holes = holes[keep[holes]]
        ax.scatter(x[holes],y[holes],marker='D',s=30,c='#ff71d0',linewidths=.8,edgecolors='#35183c')
        ax.set(xlim=(-radius,radius),ylim=(-radius,radius),aspect='equal',title=title,xticks=[],yticks=[])
        ax.plot([-radius+1,-radius+6],[-radius+1]*2,lw=3,color='#111')
        ax.text(-radius+3.5,-radius+1.55,'5 µm',ha='center',backgroundcolor='#ffffffcc')
    fig.suptitle(f"{rec['cell_id'][index]}   ·   {after['change_um'][index]:.2f} µm shift"
                 "   ·   Orange nucleus   ·   Pink uncovered candidate")
    return fig


def inspection_widget(records, controls):
    """Select a cluster, click a nucleus or step through the changes by crypt."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display

    sample = controls['name']
    def options():
        r = records[sample.value]
        final = r['nucleus_paths']['guarded']
        ids = np.arange(len(final['moved']))
        region = final['region']
        # Lead with changes around each neck, then the remaining nuclei.
        order = np.lexsort((ids,-final['change_um'],region,region == 0,~final['moved']))
        return [(f"{'Crypt '+str(region[i]) if region[i] else 'Other'} · {r['cell_id'][i].split('_')[-1]}"
                 f" · {final['change_um'][i]:.1f} µm",int(i)) for i in order]
    cell = w.Dropdown(options=options(),layout={'width':'255px'})
    prev = w.Button(description='Previous',layout={'width':'95px'})
    nex = w.Button(description='Next',layout={'width':'75px'})
    mode = w.ToggleButtons(options=['Local Bcat','Raw section'])
    angle = w.IntSlider(min=0,max=180,step=15,description='Angle (°)',continuous_update=False,
                        layout={'width':'218px'})
    out = w.Output()

    def draw(change=None):
        rec = records[sample.value]
        i = cell.value
        if i is None:
            return
        method = controls['method'].value
        if method == 'previous':
            method = 'guarded'
        angle.disabled = mode.value != 'Raw section'
        with out:
            out.clear_output(wait=True)
            if angle.disabled:
                fig = local_comparison(rec,i,method=method,field=controls['field'].value)
            else:
                routes = [rec['nucleus_paths'][k] for k in ('previous',method)]
                lines = [r['path'][i,:r['steps'][i]+1] for r in routes]
                label = 'With coverage checks' if method == 'guarded' else 'Joint assignment'
                fig = raw_sections(rec,lines,['Notebook 24',label],['#54e1e9','#ff9038'],
                                   str(rec['cell_id'][i]),angle.value)
            display(fig)
            plt.close(fig)

    def switch(change):
        cell.options = options()
        cell.index = 0
        draw()
    def click(trace,points,state):
        if points.point_inds:
            name = trace.text[points.point_inds[0]]
            cell.value = int(np.flatnonzero(records[sample.value]['cell_id']==name)[0])
    for i in (2,4):
        controls['figure'].data[i].on_click(click)
    prev.on_click(lambda _:setattr(cell,'index',(cell.index-1)%len(cell.options)))
    nex.on_click(lambda _:setattr(cell,'index',(cell.index+1)%len(cell.options)))
    sample.observe(switch,names='value')
    for control in (cell,mode,angle,controls['method'],controls['field']):
        control.observe(draw,names='value')
    draw()
    return w.VBox([w.HBox([cell,prev,nex,mode,angle],layout={'flex_flow':'row wrap'}),out])

