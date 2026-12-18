"""Visual comparison of measured, matched and basal-guided apical cells."""
import numpy as np
import pandas as pd
from . import cell_review as cells, signal_review as signal

STAGES = {'Signal only':'none','Straight sides':'initial','Junctions aligned':'aligned',
          'Spline fit':'regular','Faint retry':'checked','Accepted polygons':'accepted',
          'First matches':'strongest','Through round 2':'second','Through round 3':'third',
          'All secure matches':'anchors','First basal guides':'guides5','More basal guides':'guides6',
          'Transported basal':'transport','Fixed neighbors':'ridge','Flexible neighbors':'adaptive',
          'All IDs · provisional':'exhaustive'}
FIELDS = {'Previous':'previous','Local gain':'gained','Focused':'focused','Stronger':'stronger'}
STYLES = [('#ffffff','Outline'),('#ffb341','Basal guide'),('#6eddff','Open region'),('#ff5aa0','Unpaired'),
          ('#ff8080','Provisional ID')]


def surface(reader,name):
    root = reader.MATCH/name
    a = pd.read_csv(root/'match/apical.csv',index_col=0)
    b = pd.read_csv(root/'match/basal.csv',index_col=0)
    loc = {f'B{k}':x for k,x in zip(b.index,b[['px','py','pz']].values)}
    loc.update({f'A{k}':x for k,x in zip(a.index,a[list('xyz')].values)})
    return cells.Surface(reader.io,name,'apical',loc)


def frame(reader,name,mesh,field):
    with np.load(reader.MATCH/name/'signal.npz') as z:
        mesh.corrected = z[field]


def gallery(reader,name,patches,stages,*,zoom=1.,field='focused',flags=True):
    """One tangent window per row and identical intensity limits across columns."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    mesh = surface(reader,name)
    fig,axes = plt.subplots(len(patches),len(stages),figsize=(3.42*len(stages),3.4*len(patches)),
                            squeeze=False,layout='constrained')
    for col,(label,key) in enumerate(stages.items()):
        frame(reader,name,mesh,key if key in FIELDS.values() else field)
        if key not in FIELDS.values():
            lines,faces,_,kind = reader.outlines(name,key)
        for row,patch in enumerate(patches):
            crop = mesh.crop(patch,zoom)
            center,basis,r,ids = crop
            v,t,z = mesh.mesh('selected',crop)
            good = np.isfinite(z[t]).all(1)
            ax = axes[row,col]
            if good.any():
                ax.tripcolor(*v[:,:2].T,t[good],np.nan_to_num(z),shading='gouraud',vmin=0.,vmax=1.30,cmap='viridis')
            ax.set(xticks=[],yticks=[],aspect='equal',facecolor='#ced5db',xlim=(-r,r),ylim=(-r,r))
            if not row:
                ax.set_title(label,fontsize=11)
            if not col:
                ax.set_ylabel(name[-6:]+'  ·  '+str(patch))
            ax.plot([-.86*r,-.86*r+2.],[-.86*r]*2,lw=2.2,color='white',zorder=6)
            if key in FIELDS.values():
                continue
            take = np.isin(faces,ids)
            paths = ((lines[take]-center)@basis)[:,:,:2]
            colors = np.array([s[0] for s in STYLES])[kind[take]] if flags else 'white'
            for color,width in [('#19112c',1.8),(colors,1.)]:
                ax.add_collection(LineCollection(paths,colors=color,lw=width,capstyle='round'))
    return fig


def viewer(reader,*,initial=None,patch='B64',overlay=None):
    import ipywidgets as w
    import plotly.graph_objects as go
    organoid = w.Dropdown(options=[(n[-6:],n) for n in reader.NAMES],value=initial or reader.NAMES[-1],
                          description='Organoid')
    stage = w.Dropdown(options=list(STAGES.items()),value='adaptive',description='Outlines',
                       layout=w.Layout(width='325px'))
    image = w.Dropdown(options=list(FIELDS.items()),value='focused',description='Bcat')
    scope = w.Dropdown(options=[('Whole',0),('Whole · detailed',1),('Local',2)],value=2,description='View')
    location = w.Dropdown(description='Camera')
    zoom = w.FloatSlider(description='Radius ×',value=1.1,min=.7,max=2.6,step=.1,continuous_update=False)
    toggles = [w.Checkbox(value=i!=2 or overlay is not None,description=k,indent=False,layout=w.Layout(width='160px'))
               for i,k in enumerate(['Borders','Status colors','Tracked nuclei'])]
    status = w.HTML()
    scene = go.FigureWidget()
    state = dict(busy=False)

    def label(k):
        if k==-1:
            return 'open'
        if k<-1:
            return f'A{-2-k} · unpaired'
        if stage.value in ('transport','ridge','adaptive','exhaustive','guides5','guides6'):
            return f'B{k}'
        return f'A{k}'

    def draw(*_):
        if state['busy']:
            return
        mesh = state['mesh']
        name = organoid.value
        loc = location.value if scope.value==2 else None
        location.disabled = zoom.disabled = loc is None
        crop = mesh.crop(loc,zoom.value) if loc is not None else None
        frame(reader,name,mesh,image.value)
        fig = signal.figure(mesh,'selected',crop,cap=scope.value)
        fig.data[0].showscale = False
        key = stage.value
        if key!='none' and toggles[0].value:
            seg,faces,pair,kind = reader.outlines(name,key)
            if not toggles[1].value:
                kind[:] = 0
            keep = np.isin(faces,crop[-1]) if crop is not None else np.ones(len(faces),bool)
            for i,(color,title) in enumerate(STYLES):
                use = keep & (kind==i)
                if not use.any():
                    continue
                lines = seg[use]
                lines = lines+.035*mesh.outward[mesh.tree.query(lines.mean(1))[1]][:,None]
                if crop is not None:
                    lines = (lines-crop[0])@crop[1]
                x,y,z = np.concatenate((lines,np.full_like(lines[:,:1],np.nan)),axis=1).reshape(-1,3).T
                pairs,inverse = np.unique(pair[use],axis=0,return_inverse=True)
                text = np.array([label(a)+' / '+label(b) for a,b in pairs])[inverse.ravel()]
                fig.add_scatter3d(x=x,y=y,z=z,mode='lines',line=dict(color=color,width=2.6 if i==0 else 4),
                                  name=title,text=text.repeat(3),hovertemplate='%{text}<extra></extra>')
        if toggles[2].value and overlay is not None:
            overlay(fig,name,mesh,crop)
        elif toggles[2].value:
            t = reader.io.apical(name,stage='direct')['nuclei']
            t = t[t.valid & np.isfinite(t[list('xyz')]).all(1)]
            x = t[list('xyz')].to_numpy()
            if crop is not None:
                mask = np.isin(mesh.tree.query(x)[1],np.unique(mesh.faces[0][crop[-1]]))
                x = (x[mask]-crop[0])@crop[1]
                t = t[mask]
            fig.add_scatter3d(x=x[:,0],y=x[:,1],z=x[:,2],mode='markers',text=t.cell_id,
                              hovertemplate='%{text}<extra></extra>',name='Tracked nucleus',
                              marker=dict(size=3.4,color=t.projection_um,colorscale='Turbo',
                                          line=dict(color='#211634',width=.6)))
        fig.update_layout(height=680,margin=dict(t=110 if overlay else 55,b=15,l=0,r=20),
                          legend=dict(y=1.16 if overlay else 1.09))
        cells._redraw(scene,fig,state,(name,loc,zoom.value))
        note = 'B numbers are basal IDs. A numbers refer to the current apical fit.'
        if loc and loc.startswith('B') and key in ('ridge','adaptive','exhaustive'):
            p = pd.read_csv(reader.MATCH/name/key/'cells.csv',index_col=0)
            k = int(loc[1:])
            if k in p.index:
                r = p.loc[k]
                origin = 'Basal guide' if r.inferred else f'Apical target A{int(r.target)}'
                if key=='exhaustive' and r.provisional:
                    origin += ' · provisional ID'
                note = (f'{loc} · {origin} · {r.area_um2:.2f} µm² · q {r.q:.2f} · '
                        f'{int(r.sides)} assigned neighbors · '+('review' if r.review else ''))
            else:
                note = f'{loc} has no assigned apical area in this solution.'
        if loc and loc.startswith('A'):
            q = pd.read_csv(reader.MATCH/name/'match/apical.csv',index_col=0).loc[int(loc[1:])]
            text = f'B{int(q.flexible_basal)}' if pd.notna(q.flexible_basal) else q.flexible_status
            if key=='exhaustive' and q.flexible_status=='conflict':
                pairs = pd.read_csv(reader.MATCH/name/'match/exhaustive.csv',index_col='apical')
                if q.name in pairs.index:
                    r = pairs.loc[q.name]
                    text = f'B{int(r.basal)} · provisional ID · {r.distance_um:.1f} µm between centers'
            note = f'{loc} · independent · {q.area_um2:.2f} µm² · q {q.q:.2f} · flexible match {text}'
        status.value = f'<b>{name[-6:]}</b> · {note}'

    def reset(*_):
        state['busy'] = True
        state['mesh'] = mesh = surface(reader,organoid.value)
        location.options = mesh.loc['ids'].tolist()
        location.value = patch if patch in location.options else location.options[0]
        state['busy'] = False
        draw()
    reset()
    organoid.observe(reset,names='value')
    for control in [stage,image,scope,location,zoom,*toggles]:
        control.observe(draw,names='value')
    return w.VBox([w.HBox([organoid,scope]),w.HBox([image,stage]),w.HBox([location,zoom]),
                   w.HBox(toggles),status,scene])
