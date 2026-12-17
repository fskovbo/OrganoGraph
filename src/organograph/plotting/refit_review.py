"""Compare polygon and assignment stages using fixed physical camera locations."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from . import signal_review as signal

VACANT = '#ff514a'
CROWDED = '#16cffa'
NORMAL = '#ffffff'


class Surface(signal.Review):
    def __init__(self, path, locations):
        self.path = p = Path(path)
        self.side = p.name
        self.name = p.parent.name.split('day4p5_')[-1]
        self.loc = signal.read(locations)
        self.faces = [signal.read(p/f'level{i}.npz','faces')['faces'] for i in range(3)]
        self.n = [int(f.max())+1 for f in self.faces]
        self.xyz = signal.read(p/'level2.npz','xyz')['xyz']
        self.tree = cKDTree(self.xyz[:self.n[0]])
        self.images = signal.read(p/'contrast.npz','images')['images']
        self.corrected = signal.read(p/'corrected.npz','images')['images']
        if self.side=='apical':
            # Cameras stay on the corresponding sheet as the lumen moves.
            self.loc['center'] = self.xyz[self.loc['owner']]
        normals = signal.read(p/'level0.npz','normals')['normals']
        sign = np.sign(np.sum((self.tree.data-self.tree.data.mean(0))*normals))
        self.outward = normals*sign

    def field(self,key):
        if key=='selected':
            return self.corrected
        return super().field(key)


def _edges(rec):
    cells = rec['patches']
    edges = rec['edges'].set_index('edge_id').loc[rec['segment_edge']]
    pair = edges[['cell_a','cell_b']].to_numpy()
    empty = np.isin(pair,cells.patch_id[cells.vacant]).any(1)
    multi = np.isin(pair,cells.patch_id[cells.occupancy>1]).any(1)
    return pair,empty,multi


def _local(mesh,rec,crop):
    center,frame,r,ids = crop
    mask = np.isin(rec['segment_faces'],ids)
    t = rec['nuclei']
    xyz = t[list('xyz')].values
    select = np.isfinite(xyz).all(1)
    near = mesh.tree.query(xyz[select])[1]
    select[select] = np.isin(near,np.unique(mesh.faces[0][ids]))
    return mask,(rec['segments'][mask]-center)@frame,t.loc[select],(xyz[select]-center)@frame


def gallery(mesh,patches,stages,*,zoom=1.2,key='selected',points=True,flags=True):
    """The ID in each row is a location in the original review, never a new label."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    fig,axes = plt.subplots(len(patches),len(stages)+1,squeeze=False,layout='constrained',
                            figsize=(3.55*(1+len(stages)),3.45*len(patches)))
    for i,patch in enumerate(patches):
        crop = mesh.crop(patch,zoom)
        xyz,f,z = mesh.mesh(key,crop)
        ok = np.isfinite(z[f]).all(1)
        radius = crop[2]
        for j,(label,rec) in enumerate([('Bcat',None),*stages.items()]):
            ax = axes[i,j]
            ax.set(xticks=[],yticks=[],aspect='equal',facecolor='#ced5db',
                   xlim=(-radius,radius),ylim=(-radius,radius))
            if i==0:
                ax.set_title(label,fontsize=11)
            if j==0:
                ax.set_ylabel(f'{mesh.name}  ·  {patch}',fontsize=10)
            if ok.any():
                ax.tripcolor(*xyz[:,:2].T,f[ok],np.nan_to_num(z),shading='gouraud',vmin=0,
                             vmax=1.25,cmap='viridis',rasterized=True)
            ax.plot([-.88*radius,-.88*radius+2],[-.87*radius]*2,lw=2.2,color='white',zorder=6)
            if rec is None:
                continue
            mask,lines,t,xy = _local(mesh,rec,crop)
            _,vacant,multi = _edges(rec)
            color = np.where(vacant[mask],VACANT,np.where(multi[mask],CROWDED,NORMAL)) if flags else NORMAL
            for col,lw in [('#10072a',1.8),(color,.88)]:
                ax.add_collection(LineCollection(lines[:,:,:2],colors=col,lw=lw,capstyle='round'))
            if points:
                ax.scatter(*xy[:,:2].T,s=np.where(t.assigned_patch<0,40,18),c='#ffad25',
                           edgecolors='#251832',lw=.8,zorder=4)
    return fig


def figure(mesh,rec,*,patch=None,cap=0,zoom=1.6,key='selected',edges=True,nuclei=True,flags=True):
    """The tiny display lift on the outlines avoids coplanar depth artifacts."""
    crop = None if patch is None else mesh.crop(patch,zoom)
    fig = signal.figure(mesh,key,crop,cap=cap if crop is None else 2)
    fig.data[0].showscale = False
    if crop is None:
        mask = np.ones(len(rec['segments']),bool)
        lines = rec['segments']
        t = rec['nuclei']
        t = t.loc[np.isfinite(t[list('xyz')]).all(axis=1)]
        xyz = t[list('xyz')].values
        normals = mesh.outward[mesh.tree.query(lines.mean(1))[1]]
    else:
        mask,lines,t,xyz = _local(mesh,rec,crop)
        normals = mesh.outward[mesh.tree.query(rec['segments'][mask].mean(1))[1]]@crop[1]
    if edges:
        pair,vacant,multi = _edges(rec)
        lines = lines+.035*normals[:,None]
        vacant,multi = vacant[mask]&flags,multi[mask]&flags
        for select,color,width,name in [(~(vacant|multi),NORMAL,2,'Boundaries'),
                                          (multi,CROWDED,5,'Multiple nuclei'),
                                          (vacant,VACANT,4,'Vacant')]:
            if not select.any():
                continue
            a = lines[select]
            x,y,z = np.concatenate((a,np.full_like(a[:,:1],np.nan)),axis=1).reshape(-1,3).T
            fig.add_scatter3d(x=x,y=y,z=z,mode='lines',line=dict(color=color,width=width),name=name,
                customdata=np.repeat(pair[mask][select],3,axis=0),
                hovertemplate='Patches %{customdata[0]} / %{customdata[1]}<extra></extra>')
    if nuclei:
        depth = t.projection_um.to_numpy()
        free = t.assigned_patch.lt(0).to_numpy()
        for sel,name,size in [(~free,'Assigned',3.3),(free,'Unassigned',6.5)]:
            if not sel.any():
                continue
            texts = [f'{r.cell_id}<br>Inside {r.containing_patch} · assigned {r.assigned_patch}<br>'
                     f'{r.projection_um:.2f} µm' for r in t[sel].itertuples()]
            x,y,z = xyz[sel].T
            fig.add_scatter3d(x=x,y=y,z=z,mode='markers',text=texts,name=name,
                 hovertemplate='%{text}<extra></extra>',marker=dict(size=size,color=depth[sel],
                 coloraxis='coloraxis',line=dict(color='#211634',width=.65)))
        if 'pairs' in rec:
            pairs = rec['pairs'].query('likely')
            ids = set(pairs.outer_id)|set(pairs.inner_id)
            sel = t.cell_id.isin(ids)
            if sel.any():
                x,y,z = xyz[sel].T
                fig.add_scatter3d(x=x,y=y,z=z,mode='markers',name='Likely layer pair',
                    hoverinfo='skip',marker=dict(symbol='diamond-open',size=8,color='#ff528c',
                                                line=dict(color='#ff528c',width=2)))
    fig.update_layout(height=680,margin=dict(t=42,b=10,l=0,r=10),
        legend=dict(orientation='h',x=0,y=1.06,bgcolor='rgba(0,0,0,0)'),
        coloraxis=dict(colorscale='YlOrRd',cmin=0,cmax=20 if mesh.side=='basal' else 30,
                       colorbar=dict(title='Depth (µm)',len=.67,thickness=12)))
    return fig



def viewer(reader,initial,patch=706):
    """Reuse the camera on all geometry, field and overlay changes at one location."""
    import ipywidgets as w
    import plotly.graph_objects as go
    from IPython.display import display

    choice = w.Dropdown(options=[(n.split('day4p5_')[-1],n) for n in reader.NAMES],
                        value=initial,description='Organoid')
    side = w.ToggleButtons(options=['basal','apical'])
    stage = w.Dropdown(description='Fit',layout=w.Layout(width='395px'))
    image = w.Dropdown(options=[('Corrected','selected'),('Dense uncorrected','dense'),
                        ('First half','early'),('Second half','late')],description='Bcat')
    scope = w.Dropdown(options=[('Whole surface',0),('Whole · finer',1),('Local · full detail',2)],
                       value=2,description='View')
    location = w.Dropdown(description='Location')
    zoom = w.FloatSlider(description='Radius ×',value=1.6,min=.75,max=3.,step=.1,continuous_update=False)
    toggles = [w.Checkbox(value=True,description=k,indent=False,layout=w.Layout(width='150px'))
               for k in ('Boundaries','Nuclei','Flag conflicts')]
    scene = go.FigureWidget()
    status = w.HTML()
    state = dict(busy=False,location=None)
    def show(change=None):
        if state['busy']:
            return
        mesh = state['mesh']
        target = location.value if scope.value==2 else None
        pos = (choice.value,side.value,target,zoom.value if target is not None else None)
        v,k = stage.value
        rec = getattr(reader,side.value)(choice.value,v,k)
        fig = figure(mesh,rec,patch=target,cap=scope.value,zoom=zoom.value,key=image.value,
                     edges=toggles[0].value,nuclei=toggles[1].value,flags=toggles[2].value)
        if pos==state['location']:
            fig.update_layout(scene_camera=scene.layout.scene.camera.to_plotly_json())
        fig.update_layout(uirevision=str(pos))
        with scene.batch_update():
            scene.data = ()
            scene.add_traces(fig.data)
            scene.update_layout(fig.layout)
        state['location'] = pos
        summary = reader.stats(rec)
        status.value = (f"<b>{mesh.name} · {mesh.side}</b> &nbsp; Whole specimen · "
                        f"{summary['patches']} patches · {summary['vacant']} vacant · "
                        f"{summary['multi']} with multiple nuclei · "
                        f"{summary['assigned']} / {summary['nuclei']} assigned")
    def reset(change=None):
        state['busy'] = True
        name = choice.value
        selected = reader.selected(name)
        state['mesh'] = mesh = Surface(reader.field_dir(name,side.value),
                               reader.ROOT/'bcat_signal'/name/side.value/'locations.npz')
        if side.value=='basal':
            options = [('Recommended',(selected,'balanced')),
                       ('Previous · notebook 35',('previous','balanced')),
                       ('Previous owners · dense refit',('supported','balanced')),
                       ('More seeds',('open','balanced')),
                       ('Verified seeds',('clean-responsive','balanced')),
                       ('Before final alignment',(selected,'final')),
                       ('Narrow saddle profiles',(selected.split('+')[0],'compressed')),
                       ('3 alignment passes',(selected.split('+')[0],'precise')),
                       ('Dense control · more seeds',('open','dense'))]
            for k,label in [('15','First assignment'),('16','Joint movement'),('17','Topology'),
                            ('18','Crowded splits'),('19','Elongated splits'),('20','Vacancy moves'),
                            ('prelocal','Cross-surface and volume'),('start','Local review')]:
                options.append((label,(selected,k)))
        else:
            options = [('Depth-confirmed splits',(selected,'split')),
                       ('Direct occupancy',(selected,'direct')),
                       ('Also allow shape-based splits',(selected.split('+')[0],'split'))]
        stage.options = options
        stage.value = options[0][1]
        ids = sorted(map(int,mesh.loc['ids']))
        location.options = ids
        location.value = patch if patch in ids and name==initial and side.value=='basal' else ids[len(ids)//2]
        state['busy'] = False
        show()
    for control in (choice,side):
        control.observe(reset,names='value')
    for control in (stage,scope,image,location,zoom,*toggles):
        control.observe(show,names='value')
    reset()
    display(w.VBox([w.HBox([choice,side]),w.HBox([stage,image]),w.HBox([scope,location,zoom]),
                    w.HBox(toggles),status,scene]))
    return dict(name=choice,side=side,stage=stage,scope=scope,location=location,scene=scene)
