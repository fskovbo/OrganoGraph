"""Linked endpoint comparison and local Bcat sections for notebook 13."""
from functools import lru_cache
from io import BytesIO

import numpy as np
from scipy.spatial import cKDTree

from . import nucleus_motion as plot
from ..projection import nucleus_paths as paths

METHODS = dict(raw='Original',depth_affine='12 · Layered affine',extended='1 · Deeper tracking',
               interior='2 · Track interior',sided='3 · Wall side',paths='4 · Check paths',
               polish='5 · Interior preference')
FILTERS = {
    'changed':('Endpoint changed',lambda a,b: np.linalg.norm((a[['x','y','z']]-b[['x','y','z']]).values,axis=1)>1.e-6),
    'resolved':('Left bright only',lambda a,b:a.bright & ~b.bright),
    'new':('Right bright only',lambda a,b:b.bright & ~a.bright),
    'both':('Both bright',lambda a,b:b.bright & a.bright),
    'edge':('Near 05 edge',lambda a,b:a.near_edge | b.near_edge),
    'new_close':('New close neighbor',lambda a,b:b.close_pair & ~a.close_pair),
    'collision':('Pair under 1 µm',lambda a,b:(a.nearest_um<1.)|(b.nearest_um<1.)),
    'deep':('Deeper than 9.75 µm',lambda a,b:a.depth_um>9.75),
    'wall':('Wall traced',lambda a,b:a.wall_support>0),
    'sections':('3D sections available',lambda a,b:a.path_cost.notna())}


def load_records(sources):
    records = plot.load_records(sources,METHODS)
    for name,r in records.items():
        for group in r['groups'].values():
            xyz = group[['x','y','z']].to_numpy()
            group['nearest_um'] = cKDTree(xyz).query(xyz,k=2)[0][:,1]
        r['colors'] = dict(projection_um=('Projection (µm)',20.),contrast=('Local contrast',1.),
                           shift_um=('Total shift (µm)',4.),step_shift_um=('Stage shift (µm)',2.),
                           clearance_um=('Clearance (µm)',4.),crossing=('Crossing score',1.),
                           radial_support=('Ray support',1.),wall_support=('Wall support',1.))
        r['source'] = sources[name]
    return records


@lru_cache(maxsize=1)
def _load_traces(path):
    with np.load(path) as f:
        return dict(f)


def local_view(record, volume, index, left, right):
    """Orthogonal sections and the actual sampled trajectory brightness by depth."""
    import matplotlib.pyplot as plt
    row = record['groups']['raw'].iloc[index]
    info = record['source']
    data = _load_traces(info['traces'])
    i = int(np.flatnonzero(data['cell_id']==row.cell_id)[0])
    use = np.isfinite(data['levels'][i])
    if not use.any():
        return None
    p = paths.PathParameters(**info['parameters'])
    if 'tree' not in record:
        record['tree'] = cKDTree(record['mesh'].v)
    axes = paths.frame(record['mesh'],record['normals'],record['tree'],row.raw_vertex)
    target = record['groups']['extended'].iloc[index].target_um
    field,z = paths.sections(volume,data['origin'][i],axes,row.depth_um,target,p)
    np.testing.assert_allclose(z,data['levels'][i,use],atol=1.e-5)
    uv = {k:v[use] for k,v in zip(data['stages'],data['uv'][i])}
    axis = data['axis'][i]
    tracked = np.isfinite(axis).all()
    if not tracked:
        axis = uv[right][-1]-uv[left][-1]
        axis = axis/np.linalg.norm(axis) if np.linalg.norm(axis)>.05 else np.array([1.,0.])
    fig,ax = plt.subplots(1,4,figsize=(13,3.8),layout='constrained')
    half = len(field[0])*p.pixel_um/2
    extent = (-half,half,-half,half)
    for panel,img,title in zip(ax[:2],field[[0,-1]],
                               (f'Nucleus · {z[0]:.2f} µm',f'Target · {z[-1]:.2f} µm')):
        panel.imshow(img,origin='lower',extent=extent,cmap='magma',vmin=0,vmax=1.4)
        panel.set(xlim=(-8,8),ylim=(-8,8),title=title,xlabel='u (µm)')
    ax[0].set_ylabel('v (µm)')
    for ray,radius in zip(paths.RAYS,data['radii'][i,0]):
        if np.isfinite(radius):
            ax[0].plot(*np.array([[0,0],radius*ray]).T,color='#52e5ee',alpha=.7,lw=.9)
    ax[0].scatter(0,0,marker='+',s=110,c='white')
    # Each row samples the transverse line through the interior track.
    # Trace coordinates below are projections onto that line.
    lateral = np.linspace(-7.,7.,100)
    center = uv['interior']
    foot = center-(center @ axis)[:,None]*axis
    ribbon = paths.sample(field,foot+lateral[:,None,None]*axis,p.pixel_um)
    dz = (z[-1]-z[0])/(len(z)-1)
    ax[2].imshow(ribbon.T,extent=(-7,7,z[-1]+dz/2,z[0]-dz/2),aspect='auto',
                 vmin=0,vmax=1.4,cmap='magma')
    if tracked:
        pos = data['wall'][i,use]
        ax[2].plot(pos,z,'--',color='white',lw=1.4)
        line = pos[-1]*axis+np.array([-2.5,2.5])[:,None]*[-axis[1],axis[0]]
        ax[1].plot(*line.T,'--',color='white',lw=1.4)
    for k,color,marker,side in [(left,'#20cdf4','o','Left'),(right,'#88ee41','x','Right')]:
        u = uv[k]
        ax[1].scatter(*u[-1],marker=marker,s=72,linewidths=2,
                      **(dict(edgecolors=color,facecolors='none') if marker=='o' else dict(c=color)))
        ax[2].plot(u @ axis,z,color=color,lw=2,ls='-' if marker=='o' else ':')
        ax[3].plot(paths.sample(field,u,p.pixel_um),z,color='#007d9b' if marker=='o' else '#568400',
                   label=side,lw=2,ls='-' if marker=='o' else ':')
    ax[2].set(title='Transverse section',xlabel='Lateral position (µm)',ylabel='Depth (µm)')
    ax[3].set(title='Along each 3D path',xlabel='Local Bcat',xlim=(0.,1.55))
    for panel in ax[2:]:
        panel.set_ylim(max(z)+abs(dz)/2,min(z)-abs(dz)/2)
    ax[3].legend(fontsize=8,frameon=False)
    ax[3].grid(alpha=.18)
    fig.suptitle(f'{row.cell_id}     ○  {METHODS[left]}       ×  {METHODS[right]}',fontsize=12)
    return fig


def viewer(records, volume_loader, initial_organoid='day4p5_A06_31'):
    import ipywidgets as w
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    base,state = plot.motion_viewer(records,initial_organoid,pair=('depth_affine','polish'),
        extra_filters=FILTERS,compare_left=True,
        detail_columns=['step_shift_um','contrast','clearance_um','crossing','exposure','nearest_um','patch','reason'])
    figure = state['figure']
    for scene in ('scene','scene2'):
        figure.add_trace(go.Scatter3d(scene=scene,mode='markers',hoverinfo='skip',
                         marker=dict(size=10,symbol='diamond-open',color='#38fffa',line=dict(width=2))))
    highlights = figure.data[-2:]
    select = w.Dropdown(description='Cell',layout={'width':'290px'})
    prev = w.Button(description='Previous',layout={'width':'85px'})
    nxt = w.Button(description='Next',layout={'width':'72px'})
    preview = w.Image(format='png',layout={'width':'100%'})
    message = w.HTML()
    volume = lru_cache(maxsize=1)(volume_loader)

    def draw(change=None):
        k = state['selected'].value
        name = state['organoid'].value
        with figure.batch_update():
            for trace,menu in zip(highlights,state['modes']):
                trace.visible = k>=0
                if k>=0:
                    row = records[name]['groups'][menu.value].iloc[k]
                    pos = row[['x','y','z']].to_numpy(float)+.13*records[name]['normals'][row.vertex]
                    trace.update(x=[pos[0]],y=[pos[1]],z=[pos[2]])
        if k<0:
            preview.value = b''
            message.value = 'No nucleus selected.'
            return
        if select.value!=k:
            select.value = k
        fig = local_view(records[name],volume(name),k,*[m.value for m in state['modes']])
        if fig is None:
            preview.value = b''
            message.value = 'No local section. Check the stage reason in the table.'
        else:
            buf = BytesIO()
            fig.savefig(buf,format='png',dpi=112)
            plt.close(fig)
            preview.value = buf.getvalue()
            message.value = ''

    def choices(change=None):
        labels = records[state['organoid'].value]['groups']['raw'].cell_id
        ids = np.asarray(state['figure'].data[6].customdata,dtype=int)
        old = state['selected'].value
        select.unobserve(pick,names='value')
        try:
            select.options = [(labels.iloc[i],int(i)) for i in ids]
            if len(ids):
                select.value = old if old in ids else int(ids[0])
        finally:
            select.observe(pick,names='value')
        new = select.value if len(ids) else -1
        if new==old:
            draw()
        else:
            state['selected'].value = new

    def pick(change):
        if change['new'] is not None:
            state['selected'].value = int(change['new'])

    def browse(button):
        if select.index is not None and select.options:
            select.index = (select.index+(1 if button is nxt else -1))%len(select.options)

    prev.on_click(browse)
    nxt.on_click(browse)
    select.observe(pick,names='value')
    state['selected'].observe(draw,names='value')
    for control in [state['organoid'],state['subset'],*state['modes']]:
        control.observe(choices,names='value')
    state.update(select=select,preview=preview,next=nxt,previous=prev)
    choices()
    return w.VBox([*base.children[:-1],w.HBox([select,prev,nxt]),message,preview,state['detail']]),state


def change_plot(metrics):
    import matplotlib.pyplot as plt
    stages = list(METHODS)[2:]
    fig,ax = plt.subplots(1,4,figsize=(12,3.7),layout='constrained')
    for j,(key,label) in enumerate([('bright','Bright overlap'),('near_edge','Near fixed edge'),
                                   ('single','Single-nucleus patches'),('close_pairs','Close pairs')]):
        a = ax[j]
        a.axvline(0,color='#8996a9',ls='--',lw=1)
        for k,(name,group) in enumerate(metrics.groupby('organoid')):
            series = group.set_index('method')[key]
            delta = series.loc[stages]-series.loc['depth_affine']
            a.scatter(delta,np.arange(len(stages))+.18*(k-1),s=34,color=['#007d80','#cb561b','#6655b0'][k],
                      label=name.removeprefix('day4p5_'))
        a.set_yticks(range(len(stages)),[METHODS[m] for m in stages] if j==0 else [])
        a.tick_params(axis='y',length=0)
        a.set_title(label,fontsize=11)
        a.set_xlabel('Change from 12')
        a.grid(axis='y',alpha=.15)
        a.invert_yaxis()
        a.spines[['left','right','top']].set_visible(False)
        a.margins(x=.12,y=.15)
    fig.legend(*ax[0].get_legend_handles_labels(),loc='outside upper center',ncols=3,frameon=False)
    return fig
