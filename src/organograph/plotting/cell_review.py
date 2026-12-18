"""Plot measured surfaces, assignment history and reconstructed cell columns."""
import numpy as np
from . import refit_review as review


class Surface(review.Surface):
    """Place inspection cameras from physical points on either measured surface."""
    def __init__(self,io,name,side,centers):
        path = io.field_dir(name,side)
        loc = io.ROOT/'bcat_signal'/name/side/'locations.npz'
        super().__init__(path,loc)
        owner = self.tree.query(np.array(list(centers.values())))[1]
        z = self.outward[owner]
        z /= np.linalg.norm(z,axis=1)[:,None]
        x = np.cross(np.eye(3)[np.argmin(abs(z),axis=1)],z)
        x /= np.linalg.norm(x,axis=1)[:,None]
        self.loc = dict(ids=np.array(list(centers)),owner=owner,center=self.tree.data[owner],
                        basis=np.stack([x,np.cross(z,x)],axis=2),
                        radius=np.full(len(z),10. if side=='basal' else 6.))
        if side=='basal':
            with np.load(io.ROOT/'bcat_contours'/name/'signal.npz') as z:
                self.corrected = z['image']


def centers(rec):
    """Length-weighted centers used solely to select the same physical camera."""
    edges = rec['edges'].set_index('edge_id')
    a,b = edges.loc[rec['segment_edge'],['cell_a','cell_b']].to_numpy().T
    lines = rec['segments']
    length = np.linalg.norm(lines[:,0]-lines[:,1],axis=1)
    ids = np.r_[a,b]
    use = ids>=0
    weight = np.tile(length,2)[use]
    coords = np.tile(lines.mean(1),(2,1))[use]
    idx,codes = np.unique(ids[use],return_inverse=True)
    loc = np.stack([np.bincount(codes,weights=x*weight)/np.bincount(codes,weights=weight)
                    for x in coords.T],axis=1)
    return dict(zip(idx,loc))


def gallery(io,name,side,views,stages,*,radius=None,points=True,flags=False):
    first = next(iter(stages.values()))
    mesh = Surface(io,name,side,centers(first))
    zoom = 1. if radius is None else radius/mesh.loc['radius'][0]
    return review.gallery(mesh,views,stages,zoom=zoom,key='selected',points=points,flags=flags)


def _traces(fig,t,xyz,*,physical=False):
    """Separate artificial and excluded points from measured depth colors."""
    if len(t)==0:
        return
    regular = np.full(len(t),'Measured',object)
    regular[t.assigned_patch.to_numpy()<0] = 'Excluded'
    if 'moved' in t:
        regular[t.moved.to_numpy()] = 'Moved'
    if 'role' in t:
        regular[t.role.eq('basal partner').to_numpy()] = 'Pair retained'
        regular[t.role.eq('deeper partner').to_numpy()] = 'Pair excluded'
    if 'inside_3d' in t:
        regular[t.inside_3d.eq(False).to_numpy()] = 'Outside in 3D'
    if 'artificial' in t:
        regular[t.artificial.to_numpy()] = 'Artificial'
    colors = {'Excluded':'#fc447f','Outside in 3D':'#ef505f','Pair excluded':'#ed57bd',
              'Pair retained':'#55e7ef','Artificial':'#8cfc80','Moved':'#ffa327'}
    for group in np.unique(regular):
        mask = regular==group
        rows = t[mask]
        x,y,z = xyz[mask].T
        labels = []
        for r in rows.itertuples():
            depth = f'{r.projection_um:.2f} µm' if np.isfinite(r.projection_um) else 'Unavailable'
            info = getattr(r,'status',group)
            labels.append(f'{r.cell_id}<br>Assigned {r.assigned_patch} · {info}<br>Projection {depth}')
        marker = dict(size=(5. if physical else 3.4)+(1.5 if group!='Measured' else 0.),
                      symbol='diamond' if group=='Artificial' else 'circle',
                      line=dict(color='#192237',width=.7))
        if group=='Measured':
            marker.update(color=rows.projection_um.to_numpy(),coloraxis='coloraxis')
        else:
            marker['color'] = colors[group]
        fig.add_scatter3d(x=x,y=y,z=z,mode='markers',text=labels,marker=marker,
                          name=group,hovertemplate='%{text}<extra></extra>')


def _redraw(scene,fig,state,pos):
    if state.get('position')==pos:
        fig.update_layout(scene_camera=scene.layout.scene.camera.to_plotly_json())
    fig.update_layout(uirevision=str(pos))
    with scene.batch_update():
        scene.data = ()
        scene.add_traces(fig.data)
        scene.update_layout(fig.layout)
    state['position'] = pos


def surface_figure(mesh,rec,*,patch=None,cap=0,zoom=1.5,points=True,borders=True,flags=True):
    full = 'inside_3d' in rec['nuclei']
    fig = review.figure(mesh,rec,patch=patch,cap=cap,zoom=zoom,nuclei=False,
                        edges=borders,flags=flags and not full)
    crop = None if patch is None else mesh.crop(patch,zoom)
    if crop is None:
        t = rec['nuclei']
        t = t[np.isfinite(t[list('xyz')]).all(1)]
        x = t[list('xyz')].to_numpy()
    else:
        _,_,t,x = review._local(mesh,rec,crop)
    if points:
        _traces(fig,t,x)
    if full and borders and flags:
        pair = review._edges(rec)[0]
        data = rec['patches']
        groups = [(data.artificial,'#8cfc80','Imputed patch'),(~data.inside_3d,'#fd4456','Outside')]
        if 'absorbed' in data:
            groups.extend([(data.absorbed.gt(0) & ~data.strong_merge,'#ffb039','Merged'),
                           (data.strong_merge,'#ff64d0','Merged · strong edge')])
        for mask,color,label in groups:
            ids = data.patch_id[mask]
            use = np.isin(pair,ids).any(1)
            if crop is not None:
                use &= np.isin(rec['segment_faces'],crop[-1])
            if not use.any():
                continue
            lines = rec['segments'][use]
            lines = lines+.06*mesh.outward[mesh.tree.query(lines.mean(1))[1]][:,None]
            if crop is not None:
                lines = (lines-crop[0])@crop[1]
            x,y,z = np.concatenate((lines,np.full_like(lines[:,:1],np.nan)),axis=1).reshape(-1,3).T
            fig.add_scatter3d(x=x,y=y,z=z,mode='lines',line=dict(color=color,width=4),name=label,
                              customdata=np.repeat(pair[use],3,axis=0),
                              hovertemplate='Patches %{customdata[0]} / %{customdata[1]}<extra></extra>')
    fig.update_layout(height=670,margin=dict(t=70,b=15,l=0,r=20),legend=dict(y=1.12))
    return fig


def surfaces(reader,*,initial=None,side='basal',patch=153):
    """Interactive stage review with fixed locations and preserved camera on toggles."""
    import ipywidgets as w
    import plotly.graph_objects as go
    organoid = w.Dropdown(options=[(n[-6:],n) for n in reader.NAMES],
                          value=initial or reader.NAMES[1],description='Organoid')
    sheet = w.ToggleButtons(options=getattr(reader,'sides',['basal','apical']),value=side)
    scope = w.Dropdown(options=[('Whole',0),('Whole · detailed',1),('Local',2)],value=2,description='View')
    choice = w.Dropdown(description='Stage',layout=w.Layout(width='345px'))
    location = w.Dropdown(description='Patch')
    zoom = w.FloatSlider(description='Radius ×',value=1.35,min=.7,max=2.7,step=.1,continuous_update=False)
    toggles = [w.Checkbox(value=True,description=k,indent=False,layout=w.Layout(width='135px'))
               for k in ('Nuclei','Borders','Highlight')]
    scene = go.FigureWidget()
    status = w.HTML()
    state = dict(busy=False)
    def show(*_):
        if state['busy']:
            return
        name,side = organoid.value,sheet.value
        target = location.value if scope.value==2 else None
        location.disabled = zoom.disabled = target is None
        rec = reader.stage(name,side,choice.value)
        mesh = state['mesh']
        fig = surface_figure(mesh,rec,patch=target,cap=scope.value,zoom=zoom.value,
                             points=toggles[0].value,borders=toggles[1].value,flags=toggles[2].value)
        _redraw(scene,fig,state,(name,side,target,zoom.value))
        p = rec['patches']
        if 'artificial' in p:
            summary = f'{p.artificial.sum()} imputed · {p.vacant.sum()} vacant'
            if 'inside_3d' in p:
                summary += f' · {(~p.inside_3d).sum()} measured outside their 3D cell'
            if 'absorbed' in p:
                summary += f' · {p.absorbed.sum()} absorbed · {p.strong_merge.sum()} unions with strong edges'
        else:
            summary = f'{p.vacant.sum()} vacant · {(p.occupancy>1).sum()} with multiple projections'
        status.value = f'<b>{name[-6:]} · {side}</b> &nbsp; {len(p)} patches · {summary}'
    def reset(*_):
        state['busy'] = True
        name,side = organoid.value,sheet.value
        rec = reader.final(name,side)
        loc = centers(rec)
        if side=='apical':
            loc = {**{f'A{k}':v for k,v in centers(reader.apical(name,'strict','initial')).items()},
                   **{f'B{k}':v for k,v in loc.items()}}
            preferred = f'B{patch}'
        else:
            preferred = patch
            loc = {**centers(reader.basal(name,step='reference')),**loc}
        state['mesh'] = Surface(reader.io,name,side,loc)
        location.options = [(str(k),k) for k in loc]
        location.value = preferred if preferred in loc else next(iter(loc))
        choice.options = list(reader.stages(side).items())
        choice.value = 'independent' if 'independent' in reader.stages(side).values() else 'final'
        state['busy'] = False
        show()
    reset()
    for control in [organoid,sheet]:
        control.observe(reset,names='value')
    for control in [choice,location,zoom,scope,*toggles]:
        control.observe(show,names='value')
    return w.VBox([w.HBox([organoid,sheet]),w.HBox([scope,choice]),w.HBox([location,zoom]),
                   w.HBox(toggles),status,scene])


def _sample(volume,xyz):
    from scipy.ndimage import map_coordinates
    uv = (xyz-volume['origin_xyz'])[...,::-1]/volume['spacing_zyx']
    return map_coordinates(volume['image'],np.moveaxis(uv,-1,0),order=1,output=np.float32,
                           mode='constant',cval=np.nan,prefilter=False)


def _paths(fig,paths,color,width,label):
    x,y,z = np.concatenate((paths,np.full_like(paths[:,:1],np.nan)),axis=1).reshape(-1,3).T
    fig.add_scatter3d(x=x,y=y,z=z,mode='lines',line=dict(color=color,width=width),name=label,
                      hoverinfo='skip',showlegend=False)


def volume_figure(tissue,patch,*,stage='final',neighbors=False,points=True,unused=False,
                  opacity=.48,bcat=False,caps=True):
    """Use actual clipped caps and the exact diagonal of every stored wall quad."""
    import plotly.graph_objects as go
    fig = go.Figure()
    X = tissue.positions(stage)
    selected = [patch]+(tissue.contacts(patch) if neighbors else [])
    e = tissue.wall
    use = np.isin(e['owners'],selected).any(1)
    main = (e['owners']==patch).any(1)
    center = X[0,np.unique(e['edges'][main])].mean(0)
    top = center-X[-1,np.unique(e['edges'][main])].mean(0)
    top /= np.linalg.norm(top)
    axis = np.cross(top,np.eye(3)[np.argmin(abs(top))])
    axis /= np.linalg.norm(axis)
    basis = np.stack((axis,np.cross(top,axis),top),axis=1)
    def draw(xyz,f,label,color,alpha,raw=False):
        vid,h = np.unique(f.ravel(),return_inverse=True)
        p = xyz[vid]
        x,y,z = ((p-center)@basis).T
        a,b,c = h.reshape(-1,3).T
        options = dict(color=color)
        if raw:
            intensity = _sample(tissue.volume(),p)
            low,high = np.nanpercentile(intensity,[5,96])
            options = dict(intensity=intensity,colorscale='Viridis',cmin=low,cmax=high,showscale=False)
        fig.add_mesh3d(x=x,y=y,z=z,i=a,j=b,k=c,**options,opacity=alpha,name=label,
                       hovertemplate=label+'<extra></extra>',showlegend=True,
                       lighting=dict(ambient=.82,diffuse=.35,specular=.06))
    for central in ([False,True] if neighbors else [True]):
        keep = main if central else use&~main
        i,j = e['edges'][keep].T
        m = X.shape[1]
        f = np.stack([i,i+m,j+m,i,j+m,j],axis=1).reshape(-1,3)
        f = np.vstack([f+k*m for k in range(len(X)-1)])
        draw(X.reshape(-1,3),f,'Shared walls' if central else 'Neighbors',
             '#58a7c7' if central else '#9aafbe',opacity if central else .09,bcat and central)
        for side,layer,color in [('basal',0,'#007e88'),('apical',-1,'#e28e28')]:
            data = tissue.caps[side]
            if caps and central:
                draw(data['xyz'],data['faces'][data['patch']==patch],side.capitalize()+' cap',color,.84)
            _paths(fig,(X[layer,e['edges'][keep]]-center)@basis,color if central else '#91a0ad',4. if central else 1.8,side)
        starts = np.r_[True,np.diff(e['edge_id'])!=0]
        ends = np.r_[np.diff(e['edge_id'])!=0,True]
        ids = np.unique(np.r_[e['edges'][keep&starts,0],e['edges'][keep&ends,1]])
        _paths(fig,(X[:,ids].transpose(1,0,2)-center)@basis,
               '#183c56' if central else '#a7b3bb',3. if central else 1.2,'Junctions')
    t = tissue.nuclei
    keep = t.assigned_patch.isin(selected) if points else np.zeros(len(t),bool)
    if unused:
        keep = keep | (~t.active & (t.physical_3d_patch.isin(selected)|t.containing_patch.isin(selected)))
    chosen = t[keep]
    xyz = chosen[['nucleus_x','nucleus_y','nucleus_z']].to_numpy()
    _traces(fig,chosen,(xyz-center)@basis,physical=True)
    fig.update_layout(height=620,margin=dict(l=0,t=40,b=0,r=10),
        legend=dict(orientation='h',x=0,y=1.09),
        scene=dict(aspectmode='data',camera=dict(eye=dict(x=1.5,y=-1.5,z=.46),
                   projection=dict(type='orthographic')),
                   **{k+'axis':dict(visible=False) for k in 'xyz'}),
        coloraxis=dict(colorscale='YlOrRd',cmin=0,cmax=20,
                       colorbar=dict(title='Depth (µm)',len=.62,thickness=12)))
    return fig


def column_viewer(reader,*,initial=None,patch=153):
    import ipywidgets as w
    import plotly.graph_objects as go
    organoid = w.Dropdown(options=[(n[-6:],n) for n in reader.NAMES],
                          value=initial or reader.NAMES[1],description='Organoid')
    stage = w.Dropdown(options=[('Straight','straight'),('Entry correction','geometry'),
                                ('Image fit','image'),('Nucleus adjustment','adjusted'),
                                ('Verified cells','final')],value='final',description='Walls')
    subset = w.Dropdown(options=[('All','all'),('Outside in 3D','outside'),('Imputed','artificial'),
        ('Shuffled','moved'),('Layer pairs','pair'),('Area review','review_area'),
        ('Height review','review_height'),('Elongated apex','elongated_apex'),
        ('Assignment review','review_assignment'),('No flags','clear')],description='Show')
    choice = w.Dropdown(description='Cell',layout=w.Layout(width='340px'))
    toggles = [w.Checkbox(value=k in ('Nuclei','Caps'),description=k,indent=False,
                         layout=w.Layout(width='115px'))
               for k in ('Neighbors','Nuclei','Excluded','Bcat','Caps')]
    opacity = w.FloatSlider(description='Opacity',min=.03,max=1.,step=.05,value=.48,continuous_update=False)
    status = w.HTML()
    scene = go.FigureWidget()
    state = dict(busy=False)
    def show(*_):
        if state['busy']:
            return
        tissue,c = state['data'],choice.value
        if c is None:
            scene.data = ()
            status.value = 'No matching cells'
            return
        r = tissue.cells.loc[c]
        fields = ['neighbors','points','unused','bcat','caps']
        fig = volume_figure(tissue,c,stage=stage.value,opacity=opacity.value,
                            **{k:v.value for k,v in zip(fields,toggles)})
        _redraw(scene,fig,state,(organoid.value,c))
        status.value = (f'<b>Verified cell {c}</b> · {r.status} · height {r.height_um:.2f} µm · '
                        f'basal {r.basal_area_um2:.2f} µm² · apical {r.apical_area_um2:.2f} µm²<br>'
                        f'Neighbors {", ".join(map(str,tissue.contacts(c)))} · '
                        f'3D clearance {r.wall_clearance_um:.2f} µm · '
                        f'apical range {r.area_map_min_um2:.2f}–{r.area_map_max_um2:.2f} µm²<br>'
                        f'Apical overlap {r.independent_iou:.2f} · shape index {r.apical_shape:.2f} · '
                        f'review {", ".join(k for k in ("area","height","assignment") if r["review_"+k]) or "none"}')
    def reset(*_):
        state['busy'] = True
        if 'data' not in state or state['data'].name!=organoid.value:
            state['data'] = reader.Tissue(organoid.value)
        p = state['data'].cells
        k = subset.value
        if k=='outside':
            p = p[~p.inside_3d]
        elif k=='pair':
            p = p[p.role.eq('basal partner')]
        elif k=='clear':
            p = p[~(p.review_assignment|p.review_height|p.review_area)]
        elif k!='all':
            p = p[p[k]]
        choice.options = [(f"{i} · {r.cell_id.split('_')[-1]} · {r.status}",i) for i,r in p.iterrows()]
        choice.value = patch if patch in p.index else (p.index[0] if len(p) else None)
        state['busy'] = False
        show()
    reset()
    for c in [organoid,subset]:
        c.observe(reset,names='value')
    for c in [stage,choice,opacity,*toggles]:
        c.observe(show,names='value')
    return w.VBox([w.HBox([organoid,stage]),w.HBox([subset,choice]),w.HBox(toggles),opacity,status,scene])

def sections(tissue,edge_ids,*,fraction=.5,width=3.,follow=False):
    """Sample raw TIFF profiles at a given location along each wall.

    In a fixed plane the curve is the actual 3D trajectory projected into
    that plane. In follow mode the strip translates out of plane so that
    it passes through the trajectory at every depth.
    """
    import matplotlib.pyplot as plt
    from scipy.interpolate import interp1d
    data = tissue.volume()
    q = np.linspace(-width,width,101)
    fig,axes = plt.subplots(len(edge_ids),1,figsize=(10,2.95*len(edge_ids)),squeeze=False,
                            layout='constrained')
    for ax,edge in zip(axes[:,0],edge_ids):
        ids = np.flatnonzero(tissue.wall['edge_id']==edge)
        i,j = tissue.wall['edges'][ids].T
        x = tissue.layers[:,np.r_[i,j[-1]]]
        arc = np.r_[0.,np.linalg.norm(np.diff(x,axis=1),axis=2).mean(0).cumsum()]
        u = arc/arc[-1]
        at = interp1d(u,x,axis=1)
        p = at(fraction)
        axis = p[-1]-p[0]
        length = np.linalg.norm(axis)
        tangent = (at(min(1.,fraction+.12))-at(max(0.,fraction-.12))).mean(0)
        lateral = np.cross(axis,tangent)
        lateral /= np.linalg.norm(lateral)
        level = np.linspace(0.,1.,len(p))
        base = p[0]+level[:,None]*axis
        shift = (p-base)@lateral
        along = (p-p[0])@axis/length
        xx = np.linspace(0.,length,240)
        loc = p[0]+xx[:,None]*axis/length
        if follow:
            loc = interp1d(along,p,axis=0,fill_value='extrapolate')(xx)
            loc -= np.interp(xx,along,shift)[:,None]*lateral
        xyz = loc[None]+q[:,None,None]*lateral
        raw = _sample(data,xyz)
        lo,hi = np.nanpercentile(raw,[3,99.5])
        ax.imshow(raw,extent=[0,length,-width,width],origin='lower',aspect='auto',cmap='viridis',
                  vmin=lo,vmax=hi,interpolation='bilinear')
        ax.axhline(0,color='white',alpha=.9,ls='--',lw=1.,label='Straight')
        ax.plot(along,shift,'o-',color='#ff7759',lw=1.6,ms=3,label='Verified')
        r = tissue.edges.loc[edge]
        title = f'{tissue.name[-6:]}   ·   {int(r.cell_a)} / {int(r.cell_b)}   ·   edge {edge}'
        ax.set(title=title,ylabel='Across (µm)',xlim=(0,length),ylim=(-width,width))
    axes[0,0].legend(loc='upper right',ncol=2,fontsize=8)
    axes[-1,0].set_xlabel('Distance along the straight chord from basal to apical (µm)')
    return fig


def shape_gallery(tissue,patches):
    """Static silhouettes and two oblique views of each cell, also usable without WebGL."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    fig,axes = plt.subplots(len(patches),3,figsize=(11,3.8*len(patches)),squeeze=False,layout='constrained')
    for row,cell in enumerate(patches):
        info = tissue.cells.loc[cell]
        mask = (tissue.wall['owners']==cell).any(1)
        i,j = tissue.wall['edges'][mask].T
        X = tissue.layers
        w = np.linalg.norm(X[0,i]-X[0,j],axis=1)
        center = np.average(X[0,i],axis=0,weights=w)
        z = center-np.average(X[-1,i],axis=0,weights=w)
        z /= np.linalg.norm(z)
        x = np.cross(z,np.eye(3)[abs(z).argmin()])
        x /= np.linalg.norm(x)
        y = np.cross(z,x)
        obs = tissue.nuclei
        point = obs.loc[obs.assigned_patch==cell,['nucleus_x','nucleus_y','nucleus_z']].to_numpy()[0]
        q = np.unique(np.r_[i,j])
        for col,(h,v) in enumerate([(x,z),(y,z),(x,y)]):
            ax = axes[row,col]
            basis = np.stack((h,v),axis=1)
            p = (X[:,q]-center)@basis
            ax.add_collection(LineCollection(p.transpose(1,0,2),colors='#487795',lw=.28,alpha=.27))
            for k,color in [(0,'#006c70'),(-1,'#e48619')]:
                line = (X[k,tissue.wall['edges'][mask]]-center)@basis
                ax.add_collection(LineCollection(line,colors=color,lw=2.1,capstyle='round'))
            ax.scatter(*((point-center)@basis),color='#419c42' if info.artificial else
                       '#132d4f' if info.inside_3d else '#e4435e',s=30,zorder=4)
            ax.autoscale()
            ax.set_aspect('equal')
            ax.grid(color='#e9edf0')
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=8)
            ax.spines[['right','top']].set_visible(False)
            if row==0:
                ax.set_title(['Side · µm','Quarter turn · µm','Both caps · µm'][col],fontsize=10)
        axes[row,0].set_ylabel(f'{tissue.name[-6:]} · {cell}\n{info.height_um:.1f} µm',fontsize=10)
    return fig


def measurements(reader,*,initial=None):
    """Whole-specimen heat map on the original polygons with exact cap triangulation."""
    import ipywidgets as w
    import plotly.graph_objects as go
    organoid = w.Dropdown(options=[(n[-6:],n) for n in reader.NAMES],
                          value=initial or reader.NAMES[1],description='Organoid')
    metrics = {'Height (µm)':('height_um',12.,28.),'Basal area (µm²)':('basal_area_um2',0.,130.),
               'Apical area (µm²)':('apical_area_um2',0.,45.),'Apical / basal':('apical_basal_ratio',0.,.9),
               'Overlap (IoU)':('independent_iou',0.,1.),'Apical shape index':('apical_shape',3.6,8.),
               'Area spread':('area_spread',0.,.65),'Wall contrast':('lateral_contrast',0.,.4),
               'Area review':('review_area',0.,1.),'Height review':('review_height',0.,1.),
               'Assignment review':('review_assignment',0.,1.)}
    measure = w.Dropdown(options=list(metrics),description='Field')
    side = w.ToggleButtons(options=['basal','apical'])
    scene = go.FigureWidget()
    state = {}
    def draw(*_):
        name = organoid.value
        if name!=state.get('name'):
            state.update(name=name,tissue=reader.Tissue(name))
        data = state['tissue']
        cap = data.caps[side.value]
        col,lo,hi = metrics[measure.value]
        ids = cap['patch']
        val = data.cells.loc[ids,col].to_numpy(dtype='f')
        i,j,k = cap['faces'].T
        x,y,z = cap['xyz'].astype('f').T
        colors = ['#d7e8ee','#cf4254'] if col.startswith('review') else 'Viridis'
        fig = go.Figure(go.Mesh3d(x=x,y=y,z=z,i=i,j=j,k=k,colorscale=colors,
            intensity=val,intensitymode='cell',cmin=lo,cmax=hi,showscale=True,
            colorbar=dict(title=measure.value,len=.72,thickness=13),
            lighting=dict(ambient=.75,diffuse=.45,specular=.01),hoverinfo='skip'))
        p = data.cells
        centers = np.array([np.bincount(ids,weights=u[cap['faces']].mean(1))[p.index]/
                            np.bincount(ids)[p.index] for u in (x,y,z)])
        fig.add_scatter3d(x=centers[0],y=centers[1],z=centers[2],mode='markers',
                           marker=dict(size=6,color='rgba(0,0,0,0.01)'),showlegend=False,
                           text=[f"Patch {k} · {r.cell_id}<br>{measure.value} {float(r[col]):.3g}"
                                 for k,r in p.iterrows()],hovertemplate='%{text}<extra></extra>')
        fig.update_layout(height=600,margin=dict(l=0,t=0,r=0,b=0),
                          scene=dict(aspectmode='data',**{k+'axis':dict(visible=False) for k in 'xyz'}))
        _redraw(scene,fig,state,name)
    draw()
    for control in (organoid,measure,side):
        control.observe(draw,names='value')
    return w.VBox([w.HBox([organoid,side]),measure,scene])


def stability(cells):
    """Empirical cumulative distributions of registration sensitivity per specimen."""
    import matplotlib.pyplot as plt
    groups = list(cells.groupby('sample'))
    fig,axes = plt.subplots(2,len(groups),squeeze=False,figsize=(11,5.3),sharey=True,
                            layout='constrained')
    for col,(label,rows) in enumerate(groups):
        axes[0,col].set_title(label,fontsize=11)
        for row,(metric,factor,limit,cutoff,caption) in enumerate([
                ('area_spread',100.,120.,30.,'Area range / median (%)'),
                ('height_spread_um',1.,3.,1.5,'Straight height range (µm)')]):
            ax = axes[row,col]
            for key,color,text in [(metric,'#b7512e','All 11 maps'),
                                   ('nearby_'+metric,'#007670','Four refined maps')]:
                values = np.sort(rows[key]*factor)
                ax.step(values,100*np.arange(1,len(rows)+1)/len(rows),where='post',
                        label=text,color=color,lw=2.)
            ax.axvline(cutoff,ls='--',color='#566575',lw=1.,label='Review threshold')
            ax.set(xlim=(0,limit),ylim=(0,102),xlabel=caption)
            if col==0:
                ax.set_ylabel('Cells at or below (%)')
            ax.spines[['top','right']].set_visible(False)
            ax.grid(color='#e9edf0')
            ax.set_axisbelow(True)
    axes[0,-1].legend(loc='lower right',frameon=False,fontsize=8)
    return fig


def vacancy_map(reader):
    """Show the pre-merge centers from the side and from the high-Z pole."""
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,len(reader.NAMES),squeeze=False,figsize=(12,7),layout='constrained')
    for col,name in enumerate(reader.NAMES):
        p = reader.cells(name).set_index('patch_id')
        v = reader.vacancies(name).set_index('patch_id')
        groups = [(p[~p.artificial],'#a4aaba','Measured',5),
                  (p.loc[v.index[v.eligible]],'#208c62','Imputed',21),
                  (p.loc[v.index[~v.eligible & ~v.strong_edge.eq(True)]],'#e09110','Absorbed',23),
                  (p.loc[v.index[v.strong_edge.eq(True)]],'#bc3072','Strong edge removed',31)]
        for row,axis in enumerate(['z','y']):
            ax = axes[row,col]
            if not row:
                ax.set_title(name[-6:])
                if len(v):
                    ax.axhline(v.z_limit.iloc[0],color='#425269',ls='--',lw=1)
            for d,color,label,size in groups:
                ax.scatter(d.center_x,d['center_'+axis],s=size,c=color,label=label,
                           edgecolor='white',linewidth=.25)
            ax.set_aspect('equal',adjustable='datalim')
            ax.set(ylabel=f'{axis.upper()} (µm)',xlabel='X (µm)')
    axes[1,1 if len(reader.NAMES)>1 else 0].legend(loc='upper center',bbox_to_anchor=(.5,-.21),
                                                 ncol=4,frameon=False)
    return fig
