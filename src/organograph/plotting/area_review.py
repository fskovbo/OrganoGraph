"""Visualize lumen geometry and area sensitivity in a fixed reference frame."""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

from . import signal_review
from ..mesh.slices import mesh_plane_segments
from ..projection.directional_bcat import lift


STAGES = {'original':'Original', 'light':'Light', 'smooth':'Smooth', 'strong':'Strong'}


class SurfaceReview:
    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name.removeprefix('day4p5_')
        self.surface = signal_review.read(self.path/'surfaces.npz')
        self.patch = pd.read_csv(self.path/'patches.csv').set_index('patch_id')
        self.source = self.path.parents[1]/'bcat_signal'/self.path.name/'apical'
        self.loc = signal_review.read(self.source/'locations.npz')
        self.f = self.surface['faces']
        self.signal = None

    def crop(self, patch, zoom=1.):
        """Keep all connected faces inside a ball, including steep parts of a neck."""
        i, = np.flatnonzero(self.loc['ids']==patch)
        c,b,r = (self.loc[k][i] for k in ('center','basis','radius'))
        r = r*zoom
        x = self.surface['original']
        inside = np.linalg.norm(x-c,axis=1)<1.9*r
        ids = np.flatnonzero(inside[self.f].all(1))
        tri = self.f[ids]
        # The nearest actual patch face anchors the component in a tight fold.
        uv = tri[:,[0,1,2]].ravel(),tri[:,[1,2,0]].ravel()
        graph = coo_matrix((np.ones(tri.size),uv),shape=(len(x),len(x)))
        labels = connected_components(graph,directed=False)[1]
        owned = np.flatnonzero(self.surface['patch_id'][ids]==patch)
        seed = owned[0] if len(owned) else np.argmin(np.linalg.norm(x[tri].mean(1)-c,axis=1))
        take = labels[tri[:,0]]==labels[tri[seed,0]]
        return c,np.column_stack((b,np.cross(*b.T))),r,ids[take]

    def local(self,key,crop):
        if crop is None:
            return self.surface[key],self.f,np.arange(len(self.f))
        c,b,r,ids = crop
        vid,inv = np.unique(self.f[ids],return_inverse=True)
        return (self.surface[key][vid]-c)@b,inv.reshape(-1,3),ids

    def figure(self,key,mode,patch,whole=False):
        import plotly.graph_objects as go
        crop = None if whole else self.crop(patch)
        if mode=='Bcat':
            if self.signal is None:
                self.signal = signal_review.Review(self.source)
            # Retain signal IDs. This is a geometric transport of the measured field.
            self.signal.xyz = lift(self.surface[key],self.signal.edges)
            return signal_review.figure(self.signal,'dense',crop,cap=1 if whole else 2)
        v,f,ids = self.local(key,crop)
        x,y,z = v.astype('f').T
        a,b,d = f.astype('i').T
        trace = go.Mesh3d(x=x,y=y,z=z,i=a,j=b,k=d,flatshading=True,
                          color='#8fc1d1',showlegend=False,hoverinfo='skip',
                          lightposition=dict(x=-500,y=400,z=230),
                          lighting=dict(ambient=.32,diffuse=.83,specular=.09,roughness=.95,fresnel=0))
        owner = self.surface['patch_id'][ids]
        if mode=='Patch area':
            delta = 100*(self.patch[key]/self.patch.original-1.)
            val = delta.reindex(owner).to_numpy()
            trace.update(intensity=val.astype('f'),intensitymode='cell',colorscale='RdBu',
                         reversescale=True,cmin=-10,cmax=10,showscale=True,
                         colorbar=dict(title='Area change (%)',thickness=12,len=.68),
                         lighting=dict(ambient=.83,diffuse=.24,specular=0),
                         i=a[np.isfinite(val)],j=b[np.isfinite(val)],k=d[np.isfinite(val)])
            trace.intensity = val[np.isfinite(val)].astype('f')
            trace.color = None
        fig = go.Figure(trace)
        if mode=='Patch area' and (~np.isfinite(val)).any():
            missing = ~np.isfinite(val)
            fig.add_mesh3d(x=x,y=y,z=z,i=a[missing],j=b[missing],k=d[missing],
                           color='#979fa5',hoverinfo='skip',showscale=False)
        if not whole:
            # Centroid ownership approximates borders, so show the focus as a point.
            pts = v[f[owner==patch]].mean(1)
            if len(pts):
                p = pts[np.argmin(np.linalg.norm(pts,axis=1))]
                fig.add_scatter3d(x=[p[0]],y=[p[1]],z=[p[2]],mode='markers',
                             marker=dict(color='#ffbd44',size=4),hoverinfo='skip',showlegend=False)
        camera = dict(eye=dict(x=1.25,y=1.2,z=.84) if whole else dict(x=0,y=0,z=1.4),
                      up=dict(x=0,y=0,z=1) if whole else dict(x=0,y=1,z=0),
                      projection=dict(type='orthographic'))
        hidden = dict(visible=False)
        fig.update_layout(height=510,margin=dict(l=0,r=5,t=10,b=0),paper_bgcolor='#f6f7fa',
                  scene=dict(xaxis=hidden,yaxis=hidden,zaxis=hidden,camera=camera,
                             aspectmode='data',dragmode='orbit',bgcolor='#f6f7fa'))
        return fig


def gallery(review,patches,stage='smooth'):
    """Faceted illumination plus true mesh intersections, all at the same scale."""
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(len(patches),3,figsize=(11.6,3.8*len(patches)),
                            squeeze=False,layout='constrained')
    for row,patch in enumerate(patches):
        crop = review.crop(patch)
        r = crop[2]
        section = axes[row,2]
        for j,key in enumerate(('original',stage)):
            ax = axes[row,j]
            v,f,ids = review.local(key,crop)
            a,b,c = v[f].transpose(1,0,2)
            n = np.cross(b-a,c-a)
            n /= np.linalg.norm(n,axis=1)[:,None]
            depth = (a[:,2]+b[:,2]+c[:,2])/3.
            order = np.argsort(depth)
            order = order[n[order,2]>0.]
            light = n@np.array([-.62,.54,.57])
            ax.tripcolor(*v[:,:2].T,f[order],facecolors=light[order],
                         vmin=-.55,vmax=1.,cmap='bone',edgecolors='face',linewidth=.25)
            ax.set(xticks=[],yticks=[],facecolor='#e2e8eb',xlim=(-r,r),ylim=(-r,r),aspect='equal')
            ax.plot([-r*.9,-r*.9+2],[-r*.87]*2,lw=2.2,color='#f5b740')
            ax.text(-r*.9,-r*.80,'2 µm',fontsize=8,bbox=dict(color='white',alpha=.8,pad=1,lw=0))
            ax.axhline(0,color='#ee903a',lw=.8,ls='--')
            seg = mesh_plane_segments(v,f,axis=1,position=0.)
            section.add_collection(LineCollection(seg[:,:,[0,2]],colors=['#2f597c','#d75823'][j],
                                                   lw=2.4 if j==0 else 1.35,label=STAGES[key]))
            if row==0:
                ax.set_title(STAGES[key]+' surface')
        axes[row,0].set_ylabel(f'{review.name}   ·   apical patch {patch}')
        section.set(xlim=(-r,r),ylim=(-r,r),aspect='equal',xlabel='Across patch (µm)',ylabel='Height (µm)')
        section.set_title(f'Section   ·   area {100*(review.patch.loc[patch,stage]/review.patch.loc[patch,"original"]-1):+.2f}%')
        section.legend(loc='lower left',frameon=False,fontsize=9)
        section.spines[['right','top']].set_visible(False)
    return fig



def viewer(root,names,*,initial,patch):
    """Switch geometry on one camera and retain the reference patch IDs."""
    import ipywidgets as w
    import plotly.graph_objects as go

    name = w.Dropdown(options=[(n.removeprefix('day4p5_'),n) for n in names],value=initial,
                      layout=w.Layout(width='150px'))
    key = w.ToggleButtons(options=[(v,k) for k,v in STAGES.items()],value='smooth')
    mode = w.ToggleButtons(options=['Shape','Patch area','Bcat'])
    cell = w.Dropdown(description='Patch',style={'description_width':'40px'},layout=w.Layout(width='140px'))
    whole = w.Checkbox(value=False,description='Whole lumen',indent=False,layout=w.Layout(width='140px'))
    largest = w.Button(description='Largest change',layout=w.Layout(width='135px'))
    scene = go.FigureWidget()
    status = w.HTML()
    review = None
    busy = False
    last = None

    def show(change=None):
        nonlocal last
        if busy:
            return
        pos = (name.value,whole.value,cell.value if not whole.value else None)
        fig = review.figure(key.value,mode.value,cell.value,whole.value)
        if last==pos:
            fig.update_layout(scene_camera=scene.layout.scene.camera.to_plotly_json())
        fig.update_layout(uirevision=str(pos))
        with scene.batch_update():
            scene.data = ()
            scene.add_traces(fig.data)
            scene.update_layout(fig.layout)
        last = pos
        row = review.patch.loc[cell.value]
        area = row[key.value]
        delta = 100*(area/row.original-1.)
        region = max(('supplied','recovered','tube'),key=lambda k:row[k+'_fraction'])
        flag = ' &nbsp; <b>Review area sensitivity</b>' if row.sensitive else ''
        status.value = (f'<b>{review.name} · patch {cell.value}</b> &nbsp; {region} · '
                        f'{row.original:.2f} → {area:.2f} µm² ({delta:+.2f}%) {flag}')

    def select(change=None):
        nonlocal review,busy
        busy = True
        try:
            review = SurfaceReview(Path(root)/name.value)
            cell.options = sorted(map(int,review.patch.index))
            cell.value = patch if change is None else int(review.patch.change_pct.abs().idxmax())
        finally:
            busy = False
        show()

    def jump(_):
        cell.value = int(review.patch.change_pct.abs().idxmax())
        whole.value = False

    name.observe(select,names='value')
    largest.on_click(jump)
    for control in (key,mode,cell,whole):
        control.observe(show,names='value')
    select()
    box = w.VBox([w.HBox([name,cell,whole,largest]),key,mode,status,scene])
    return box,dict(name=name,cell=cell,whole=whole,stage=key,mode=mode,scene=scene,status=status)


def area_plot(records):
    """Show patch-wise effects with equal emphasis on small and large patches."""
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,len(records),figsize=(12,3.8),sharey=True,layout='constrained')
    for ax,(name,t) in zip(np.atleast_1d(axes),records.items()):
        kinds = t[['supplied_fraction','recovered_fraction','tube_fraction']].idxmax(axis=1)
        for tag,color in [('supplied','#347096'),('recovered','#cd6d23'),('tube','#a72765')]:
            q = t.loc[kinds.eq(tag+'_fraction')]
            ax.scatter(q.original,q.change_pct,c=color,label=tag,s=14,alpha=.72,linewidths=0)
        ax.axhline(0,color='#162f40',lw=.8)
        ax.axhline(-5,color='#5a6572',lw=.8,ls='--')
        ax.set(xscale='log',xlabel='Original area (µm²)',title=name.removeprefix('day4p5_'))
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Change in area (%)')
    axes[-1].legend(frameon=False,loc='lower right')
    return fig

