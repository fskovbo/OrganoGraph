"""Inspection of measured nuclei and 3D Bcat evidence without changing assignments."""
import numpy as np
from ..projection.interior_tracking import sample, unit, _basis


def local_basis(axis,normal):
    # The first plane shows the maximum slope of the proposed membrane.
    lateral = normal - (normal@axis)*axis
    if np.linalg.norm(lateral)<1.e-5:
        return _basis(axis[None])[0]
    u = unit(lateral)
    return np.stack((u,np.cross(axis,u)))


def cuts(volume,t,records,*,paths=None,radius=10.,detail=True):
    """Two orthogonal physical sections and a view in the proposed sheet plane."""
    import matplotlib.pyplot as plt
    xyz = t[['nucleus_'+v for v in 'xyz']].to_numpy()
    fig,axes = plt.subplots(len(records),3,squeeze=False,figsize=(10.8,3.54*len(records)),layout='constrained')
    for row,r in enumerate(records.itertuples()):
        x = np.array([r.x,r.y,r.z])
        g = np.array([r.gx,r.gy,r.gz])
        n = np.array([r.nx,r.ny,r.nz])
        u,v = local_basis(g,n)
        a,b = local_basis(n,g)
        for k,(h,w) in enumerate([(u,g),(v,g),(a,b)]):
            ax = axes[row,k]
            limit = radius if k<2 else radius*.60
            line = np.linspace(-limit,limit,201)
            im = sample(volume,x+line[None,:,None]*h+line[:,None,None]*w)
            lo,hi = np.nanpercentile(im,[8,99])
            ax.imshow(im,vmin=lo,vmax=max(hi,lo+500.),extent=(-limit,limit,limit,-limit),
                      cmap='magma',interpolation='bilinear')
            if not row:
                ax.set_title(['Along tissue depth','Rotated 90°','Along proposed interface'][k],fontsize=10)
            ax.set(xticks=[],yticks=[])
            if k==0:
                ax.set_ylabel(r.source_id.split('_')[-1]+' · '+r.method)
            if detail:
                if k<2:
                    if abs(w@n)>.15:
                        ax.plot([-1.85,1.85],[1.85*(h@n)/(w@n),-1.85*(h@n)/(w@n)],
                            color='#88fbfd',lw=1.6,ls='--')
                    if paths is not None:
                        for idx in [r.i,r.j]:
                            if idx<0:
                                continue
                            path = paths['full'][idx]-x
                            mask = paths['valid'][idx] & (abs(path@np.cross(h,w))<2.4)
                            ax.plot(np.where(mask,path@h,np.nan),path@w,c='#ffffff',lw=.8)
                else:
                    ax.add_patch(plt.Circle((0.,0.),1.86,fill=False,color='#88fbfd',lw=1.,ls='--'))
                dx = xyz-x
                use = np.where((abs(dx@np.cross(h,w))<2.) & (np.linalg.norm(dx,axis=1)<limit-.3))[0]
                for i in use:
                    ax.plot(dx[i]@h,dx[i]@w,'o',mec='#99ff93' if i in (r.i,r.j) else 'white',
                            mfc='none',mew=1.3,ms=8)
                    ax.text(dx[i]@h,dx[i]@w-.55,t.cell_id.iloc[i].split('_')[-1],
                            fontsize=7,color='white',ha='center',clip_on=True)
            ax.plot([-.86*limit,-.86*limit+2],[.86*limit]*2,'w',lw=2.)
            ax.set(xlim=(-limit,limit),ylim=(limit,-limit))
    return fig


def surface_viewer(reader,*,name=None,patch='A116'):
    """Keep the original flexible network and the projected marker locations fixed."""
    from . import apical_review

    def overlay(fig,name,mesh,crop):
        t = reader.read(name,'flags')
        xyz = t[['ax','ay','az']].to_numpy()
        if crop is not None:
            valid = np.isin(mesh.tree.query(xyz)[1],np.unique(mesh.faces[0][crop[-1]]))
            xyz = (xyz[valid]-crop[0])@crop[1]
            t = t[valid]
        palette = [('Layer + barrier','#fa318f'),('Possible layer','#fc8cac'),
                   ('End toward basal','#fccc35'),('End toward apex','#fc6819'),
                   ('Divider near apex','#38e6e9'),('Regional sheet','#ffbd97'),('Priority','#c3a3ff'),('Other','#eeeeee')]
        codes = np.select([t.stronger,t.layer,t.end_only&t.end_toward_basal,t.end_only,
                           t.divider_to_apex,t.regional,t.priority],list(range(7)),default=7)
        for k,(label,color) in enumerate(palette):
            if not (codes==k).any():
                continue
            coords = xyz[codes==k]
            rows = t[codes==k]
            text = []
            for r in rows.itertuples():
                basal = 'B'+str(r.assigned_patch) if r.active else 'excluded from basal assignment'
                apical = 'A'+str(r.apical_id) if r.apical_id>=0 else 'open'
                text.append(f'{r.cell_id} · {r.flag}<br>{basal} · projected to {apical}'
                            f'<br>{r.depth_um:.1f} µm from basal · {r.apical_distance_um:.1f} µm apical path')
            fig.add_scatter3d(x=coords[:,0],y=coords[:,1],z=coords[:,2],mode='markers',
                              marker=dict(size=5.8 if k<4 else 3.8 if k<7 else 2.6,color=color,
                                          line=dict(color='#211634',width=.7)),
                              name=label,text=text,hovertemplate='%{text}<extra></extra>')
        fig.update_layout(margin=dict(t=115),legend=dict(y=1.17,font=dict(size=11)))
    return apical_review.viewer(reader.data,initial=name or reader.NAMES[-1],patch=patch,overlay=overlay)


def longitudinal(reader,name,i,*,detail=True):
    """Two orthogonal sections following a curved centerline, shown in physical units."""
    import matplotlib.pyplot as plt
    p = reader.paths(name)
    use = p['valid'][i]
    z = p['z'][use]
    spacing = z[1]-z[0]
    with np.load(reader.ROOT/name/'walls.npz') as w:
        r,c,v = [w[k][i,use] for k in ('radius','contrast','sections')]
    fig,axes = plt.subplots(1,2,figsize=(10.,2.8),layout='constrained',sharey=True)
    for k,ax in enumerate(axes):
        h = k*4
        field = np.column_stack((v[:,h+8,:0:-1],v[:,h]))
        lo,hi = np.nanpercentile(field,[6,99])
        ax.imshow(field.T,extent=(z[0]-.5*spacing,z[-1]+.5*spacing,-5.74,5.74),
                  origin='lower',aspect='auto',cmap='magma',vmin=lo,vmax=max(hi,lo+500.))
        if detail:
            for j,sign in [(h,1),(h+8,-1)]:
                ax.plot(z,np.where(c[:,j]>.075,sign*r[:,j],np.nan),lw=1,c='#52f5e1')
            ref = p['ref'][i,use]-p['full'][i,use]
            ax.plot(z,(ref*p['axes'][i,use,k]).sum(1),'--',color='white',lw=1.)
            ax.plot(0.,0.,'o',ms=7,mfc='none',mec='#99ff93')
        ax.set(xlabel='Basal  ←  Distance from nucleus (µm)  →  Apical',title=['First section','Rotated 90°'][k])
    axes[0].set_ylabel('Transverse distance (µm)')
    return fig


def divider_view(reader,name,row):
    """Show the physical width of the raw section spanned by the two tracks."""
    import matplotlib.pyplot as plt
    with np.load(reader.ROOT/name/'dividers.npz') as data:
        a,b,tip,valid,v = [data[k][row] for k in ('first','second','points','valid','crest')]
        depth = data['depth']
    keep = (depth<depth[valid].max()+2.) if valid.any() else np.ones(len(depth),bool)
    gap = np.linalg.norm(a-b,axis=1)
    h = np.linspace(-5.,5.,121)
    x = .5*(a+b)[:,None]+h[None,:,None]*unit(b-a)[:,None]
    signal = sample(reader.volume(name),x)
    use = abs(h)[None,:]<=gap[:,None]/2+.8
    signal[~use] = np.nan
    mid = .5*(a+b)
    y = ((tip-mid)*unit(b-a)).sum(1)
    fig,ax = plt.subplots(figsize=(8.,3.2),layout='constrained')
    lo,hi = np.nanpercentile(signal,[5,99])
    ax.imshow(signal.T,extent=(depth[0]-.225,depth[-1]+.225,-5.,5.),
              origin='lower',aspect='auto',cmap='magma',vmin=lo,vmax=max(hi,lo+500.))
    ax.set_facecolor('#e9ecf0')
    ax.plot(depth,np.where(valid & (v>=.17),y,np.nan),c='#5af0e9',lw=1.6)
    for sign in (-1,1):
        ax.plot(depth,gap*sign/2,color='white',lw=1.,ls='--')
    ax.set(xlim=(depth[keep].max(),0),ylim=(-5.,5.),ylabel='Distance from midpoint (µm)',
           xlabel='Distance from common apical limit (µm)    →    apical')
    return fig


def inspector(reader):
    """Browse raw sections and taper or layer evidence by original nucleus ID."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display
    specimen = w.Dropdown(options=[(n[-6:],n) for n in reader.NAMES],value=reader.NAMES[-1],
                          description='Organoid')
    kind = w.Dropdown(options=['Layer regions','Possible ends','Priority crowding',
                              'All crowding','Lateral divider','Any measured nucleus'],
                      description='Review',layout=w.Layout(width='320px'))
    nucleus = w.Dropdown(description='Nucleus',layout=w.Layout(width='385px'))
    event = w.Dropdown(description='Interface',layout=w.Layout(width='385px'))
    divider = w.Dropdown(description='Neighbor',layout=w.Layout(width='385px'))
    detail = w.Checkbox(value=True,description='Overlays',indent=False)
    radius = w.IntSlider(description='Radius µm',min=6,max=17,value=10,continuous_update=False)
    status = w.HTML()
    output = w.Output()
    state = dict(busy=False)

    def draw(*_):
        if state['busy']:
            return
        i = nucleus.value
        with output:
            output.clear_output(wait=True)
            if i is None:
                status.value = 'No matching nuclei in this specimen.'
                return
            t = state['t']
            r = t.loc[i]
            name = specimen.value
            e = event.value
            b = 'B'+str(r.assigned_patch) if r.active else 'Excluded from basal assignment'
            group = (f'A{r.apical_id} · {int(r.projected)} projected, {int(r.active_projected)} active'
                     if r.reason=='fitted' else 'Outside accepted polygons')
            info = f'<b>{r.cell_id} · {r.flag}</b> · {b} · {group}'
            if r.regional:
                info += '<br>Crosses a sheet identified between other nuclei. No partner inferred.'
            if isinstance(r.partners,str):
                info += '<br>Candidate partners ' + r.partners.replace('|',', ')
            def show(fig):
                display(fig)
                plt.close(fig)
            if e is not None:
                a = state['events'].loc[e]
                claim = ('layer candidate' if a.layer else 'possible endpoint' if a.end else
                         'transverse signal only' if a.transverse else 'diagnostic crossing only')
                info += (f'<br>Event {e} · {claim} · normal agreement {a.tensor_cosine:.2f} · '
                         f'ring support {a.coverage:.0%} · offset grids {a.grid_votes}/2 · '
                         f'barrier increase {a.increase:.2f}')
                show(cuts(state['volume'],t,state['events'].loc[[e]],paths=state['paths'],
                          radius=radius.value,detail=detail.value))
            else:
                info += '<br>No candidate crossing detected.'
            status.value = info
            show(longitudinal(reader,name,i,detail=detail.value))
            if divider.value is not None:
                show(divider_view(reader,name,divider.value))

    def select(*_):
        if state['busy']:
            return
        state['busy'] = True
        i = nucleus.value
        t,d,v = state['t'],state['events'],state['dividers']
        choices,neighbors = [],[]
        if i is not None:
            rows = d[(d.i==i)|(d.j==i)].sort_values('quality',ascending=False)
            first = t.at[i,'event']
            for k,r in rows.iterrows():
                tag = 'pair' if r.layer else 'end' if r.end else 'test'
                label = f'{k} · {r.method} · {tag}'
                if r.j>=0:
                    other = r.j if i==r.i else r.i
                    label += ' · '+t.at[other,'cell_id'].split('_')[-1]
                choices.append((label,k))
            choices.sort(key=lambda x:x[1]!=first)
            for k,r in v[(v.i==i)|(v.j==i)].sort_values('continuous_um',ascending=False).iterrows():
                other = r.j if i==r.i else r.i
                label = t.at[other,'cell_id'].split('_')[-1]
                text = 'limited view' if r.shared_limit else f'{r.to_apex_um:.1f} µm to apex'
                neighbors.append((f'{label} · {r.group} · {text}',k))
        event.options = choices+[('Hide cross sections',None)]
        event.index = 0
        divider.options = neighbors+[('Hide divider',None)]
        divider.index = 0
        state['busy'] = False
        draw()

    def reset(*_):
        state['busy'] = True
        name = specimen.value
        if state.get('name')!=name:
            state.update(name=name,t=reader.read(name,'flags'),events=reader.read(name,'events'),
                         dividers=reader.read(name,'dividers'),volume=reader.volume(name),paths=reader.paths(name))
        t = state['t']
        pick = [t.layer|t.regional,t.end_only,t.priority,t.crowded,t.divider_to_apex,np.ones(len(t),bool)][kind.index]
        rows = t.loc[pick].sort_values(['stronger','layer','end_only','apical_id','cell_id'],
                                       ascending=[False,False,False,True,True])
        nucleus.options = [(f"{r.cell_id.split('_')[-1]} · A{r.apical_id} · {r.flag}",r.Index)
                           for r in rows.itertuples()]
        if len(rows):
            nucleus.index = 0
        state['busy'] = False
        select()

    reset()
    for control in (specimen,kind):
        control.observe(reset,names='value')
    nucleus.observe(select,names='value')
    for control in (event,radius,detail,divider):
        control.observe(draw,names='value')
    return w.VBox([w.HBox([specimen,kind]),w.HBox([nucleus,event]),w.HBox([divider,detail]),
                   radius,status,output])


def sheet_viewer(reader):
    """Show linked sheet samples in physical XYZ. Independent samples are not triangulated."""
    import ipywidgets as w
    import plotly.graph_objects as go
    from ..projection.interior_tracking import rays
    from .cell_review import _redraw
    regions = reader.combined('regions')
    choices = []
    for (spec,k),part in regions.groupby(['specimen','sheet_id']):
        name = next(n for n in reader.NAMES if n.endswith(spec))
        ids = ', '.join(part.cell_id.str.split('_').str[-1])
        choices.append((len(part),f'{spec} · {int(k)} · {ids}',(name,int(k))))
    options = [(label,pair) for _,label,pair in sorted(choices,reverse=True)]
    pick = w.Dropdown(options=options,description='Sheet',layout=w.Layout(width='520px'))
    walls = w.Checkbox(value=False,description='Lateral Bcat ridges',indent=False)
    fig = go.FigureWidget()
    state = {}

    def draw(*_):
        name,k = pick.value
        t = reader.read(name,'flags')
        ids = reader.read(name,'regions').query('sheet_id==@k')
        g = reader.read(name,'sheet_samples').query('group==@k')
        p = reader.paths(name)
        scene = go.Figure()
        for grid,c in [(0,'#1cc2b6'),(1,'#2976c1')]:
            sample_points = g[g.grid==grid][list('xyz')].values
            if len(sample_points):
                scene.add_scatter3d(x=sample_points[:,0],y=sample_points[:,1],z=sample_points[:,2],
                                    name=f'Grid {grid+1}',mode='markers',marker=dict(color=c,size=4))
        if walls.value:
            with np.load(reader.ROOT/name/'walls.npz') as data:
                radius,contrast = data['radius'],data['contrast']
        for r in ids.itertuples():
            i = t.index[t.cell_id.eq(r.cell_id)].item()
            x = t.loc[i,['nucleus_x','nucleus_y','nucleus_z']].to_numpy(dtype=float)
            path = p['full'][i,p['valid'][i]]
            path = np.vstack([t.loc[i,['bx','by','bz']].to_numpy(float),path,
                              t.loc[i,['ax','ay','az']].to_numpy(float)])
            label = r.cell_id.split('_')[-1]+' · '+r.side+('' if r.paired else ' · regional')
            c = '#c74686' if r.side=='basal' else '#d47518'
            scene.add_scatter3d(x=path[:,0],y=path[:,1],z=path[:,2],mode='lines',
                                name=label,line=dict(color=c,width=4),legendgroup=label)
            points = np.vstack([path[0],x,path[-1]])
            scene.add_scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode='markers+text',
                                marker=dict(size=[3,7,3],color=c),text=['B',r.cell_id.split('_')[-1],'A'],
                                textposition='top center',showlegend=False,legendgroup=label)
            if walls.value:
                pos = (p['full'][i,:,None]+radius[i,:,:,None]*(rays(16)@p['axes'][i,:,:2]))
                line = pos[contrast[i]>.16]
                scene.add_scatter3d(x=line[:,0],y=line[:,1],z=line[:,2],mode='markers',
                                    marker=dict(size=1.6,color=c,opacity=.28),name=label,
                                    showlegend=False,legendgroup=label)
        scene.update_layout(scene=dict(aspectmode='data',xaxis_title='X (µm)',yaxis_title='Y (µm)',
                                       zaxis_title='Z (µm)'),height=550,margin=dict(t=10,b=10,l=10,r=10))
        _redraw(fig,scene,state,(name,k))
    for control in (pick,walls):
        control.observe(draw,names='value')
    draw()
    return w.VBox([w.HBox([pick,walls]),fig])
