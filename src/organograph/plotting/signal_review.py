"""Matched signal views on the same triangles. No TIFF, fitter or JIT required."""
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..projection.directional_bcat import lift


LABELS = {
    'boosted':'Local gain',
    'original':'Original sampling', 'level1':'One subdivision', 'dense':'Two subdivisions',
    'early':'First half', 'late':'Second half', 'round':'Isotropic control',
    'soft':'Mild sharpening', 'sharp':'Directional sharpening', 'strong':'Strong sharpening',
    'bridge':'Continuity only', 'combined':'Peak + continuity',
    'pointwise':'Before damping', 'regularized':'Damped axis', 'selected':'Guarded + continuity', 'stable':'With fine smoothing', 'fringe':'Fine continuity', 'guarded':'Guarded axis',
    'ripples':'Fine residual (%)', 'axis':'Broad axis', 'along':'Along the ridge', 'revised':'Axis + continuity',
    'delta':'Signed change', 'gain':'Continuity gain', 'ratio':'Width ratio',
    'confidence':'Direction confidence', 'depth':'Depth persistence',
    'interruptions':'Short gaps (%)', 'width':'Mean width (µm)',
}
SCALES = {'delta':('RdBu_r',-.16,.16),'gain':('inferno',0,.15),
          'confidence':('magma',0,1),'ratio':('plasma',1,1.65),
          'depth':('magma',.65,1),'interruptions':('inferno',0,10),'width':('plasma',.75,1.55),'ripples':('inferno',0,2.0)}
DEFAULT = ('original','level1','dense','selected','delta')


def read(file,*keys):
    with np.load(file) as s:
        return {key:s[key] for key in (keys or s.files)}


class Review:
    """Load one organoid side. Reference patch IDs only select camera locations."""
    def __init__(self, path):
        p = self.path = Path(path)
        self.side = p.name
        self.name = p.parent.name.split('day4p5_')[-1]
        self.loc = read(p/'locations.npz')
        self.faces = [read(p/f'level{i}.npz','faces')['faces'] for i in range(3)]
        self.edges = [read(p/f'level{i}.npz','edge')['edge'] for i in (1,2)]
        self.n = [int(f.max())+1 for f in self.faces]
        self.xyz = read(p/'level2.npz','xyz')['xyz']
        self.images = read(p/'contrast.npz','images')['images']
        self.maps = read(p/'local.npz')
        self.direction = read(p/'direction.npz','axis','ratio','confidence')
        self.tree = cKDTree(self.xyz[:self.n[0]])

    def suggest(self, key='change', count=3):
        scores = self.maps[key][self.loc['owner']]
        seen = []
        for i in np.argsort(-scores):
            if all(np.linalg.norm(self.loc['center'][i]-self.loc['center'][j])>self.loc['radius'][i] for j in seen):
                seen.append(i)
                if len(seen)>=count:
                    break
        return [int(k) for k in self.loc['ids'][seen]]

    def field(self, key):
        if key in ('original','level1','dense','early','late'):
            return self.images[:,{'early':1,'late':2}.get(key,0)]
        if key in ('ratio','confidence'):
            return self.direction[key]
        if key in self.maps:
            return lift(self.maps[key],self.edges)*(100 if key in ('interruptions','ripples') else 1)
        with np.load(self.path/'corrected.npz') as data:
            if key=='delta':
                return data['selected']
            if key=='gain':
                return data['bridge']
            return self.images[:,0]+data[key]

    def crop(self, patch, zoom=1.):
        """One connected front-facing component of original triangles."""
        idx, = np.flatnonzero(self.loc['ids']==patch)
        c,b,r = (self.loc[k][idx] for k in ('center','basis','radius'))
        r = r*zoom
        normal = np.cross(*b.T)
        vertices = np.asarray(self.tree.query_ball_point(c,1.9*r+1.))
        mask = np.zeros(self.n[0],bool)
        mask[vertices] = True
        ids = np.flatnonzero(mask[self.faces[0]].all(1))
        tri = self.xyz[self.faces[0][ids]]-c
        u,v,w = tri.transpose(1,0,2)
        cross = np.cross(v-u,w-u)
        dot = cross@normal
        seed = np.argmin(np.linalg.norm(tri.mean(1),axis=1))
        keep = dot*np.sign(dot[seed])>.18*np.linalg.norm(cross,axis=1)
        ids = ids[keep]
        f = self.faces[0][ids]
        # Join faces only over shared edges, including around crypt necks.
        edge = np.sort(f[:,[[0,1],[1,2],[0,2]]].reshape(-1,2),1).astype(np.int64)
        code = edge[:,0]*self.n[0]+edge[:,1]
        order = np.argsort(code)
        j = np.flatnonzero(np.diff(code[order])==0)
        pairs = (order[j]//3,order[j+1]//3)
        graph = coo_matrix((np.ones(len(j)),pairs),shape=(len(f),len(f)))
        _,label = connected_components(graph,directed=False)
        start = np.argmin(np.linalg.norm(tri[keep].mean(1),axis=1))
        return c,np.column_stack((b,normal)),r,ids[label==label[start]]

    def mesh(self, key, crop=None, cap=2):
        level = min({'original':0,'level1':1}.get(key,2),cap)
        field = self.field(key)
        if crop is None:
            n = self.n[level]
            return self.xyz[:n],self.faces[level],field[:n]
        center,frame,_,ids = crop
        f = self.faces[level].reshape(-1,4**level,3)[ids].reshape(-1,3)
        vertex,inverse = np.unique(f,return_inverse=True)
        return (self.xyz[vertex]-center)@frame,inverse.reshape(-1,3),field[vertex]


def gallery(review, patches, fields=DEFAULT, *, zoom=1., axes_on=(), size=3.0):
    """Common scale for every intensity map. Grey shows unmeasured surface."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    fig,axes = plt.subplots(len(patches),len(fields),squeeze=False,layout='constrained',
                            figsize=(size*len(fields),size*len(patches)))
    for row,patch in enumerate(patches):
        crop = review.crop(patch,zoom)
        c,frame,r,ids = crop
        for col,key in enumerate(fields):
            ax = axes[row,col]
            xyz,f,values = review.mesh(key,crop)
            cmap,low,high = SCALES.get(key,('viridis',0,1.30))
            valid = np.isfinite(values[f]).all(1)
            if np.any(valid):
                ax.tripcolor(*xyz[:,:2].T,f[valid],np.nan_to_num(values),shading='gouraud',
                             vmin=low,vmax=high,cmap=cmap,rasterized=True)
            ax.set(aspect='equal',facecolor='#ced5db',xlim=(-r,r),ylim=(-r,r),xticks=[],yticks=[])
            if row==0:
                ax.set_title(LABELS[key],fontsize=11)
            if col==0:
                ax.set_ylabel(f'{review.name}   {review.side}   {patch}',fontsize=10)
            if key in axes_on:
                vid = np.unique(review.faces[0][ids])
                uv = (review.xyz[vid]-c)@frame[:,:2]
                _,take = np.unique(np.floor(uv/(.25*r)),axis=0,return_index=True)
                direction = review.direction['axis'][vid]@frame[:,:2]
                a = take[review.direction['confidence'][vid[take]]>.35]
                diff = direction[a]*.087*r
                ax.add_collection(LineCollection(np.stack((uv[a]-diff,uv[a]+diff),1),
                                                 color='white',linewidths=1.35))
            length = 2 if r>2.7 else 1
            ax.plot([-.89*r,-.89*r+length],[-.87*r]*2,color='white',lw=2.2)
            ax.text(-.89*r,-.80*r,f'{length} µm',fontsize=8,color='white',
                    bbox=dict(facecolor='black',edgecolor='none',alpha=.38,pad=1))
    return fig


def figure(review, key, crop=None, *, cap=2, axes_on=False):
    """Uniform lighting, explicit vertex intensity, no mesh simplification on crops."""
    import plotly.graph_objects as go
    import matplotlib as mpl
    xyz,faces,z = review.mesh(key,crop,cap)
    cmap,low,high = SCALES.get(key,('viridis',0,1.30))
    colors = [mpl.colors.to_hex(c) for c in mpl.colormaps[cmap](np.linspace(0,1,65))]
    keep = np.isfinite(z[faces]).all(axis=1)
    x,y,v = xyz.astype('f').T
    light = dict(ambient=1,diffuse=0,specular=0,fresnel=0,roughness=1)
    i,j,k = faces[keep].T
    fig = go.Figure(go.Mesh3d(x=x,y=y,z=v,i=i,j=j,k=k,lighting=light,
            intensity=z.astype('f'),intensitymode='vertex',colorscale=colors,cmin=low,cmax=high,
            showscale=True,colorbar=dict(thickness=12,len=.73,title=LABELS[key]),
            hovertemplate='%{intensity:.3f}<extra></extra>',showlegend=False))
    if not keep.all():
        ids,inverse = np.unique(faces[~keep],return_inverse=True)
        a,b,d = xyz[ids].T
        i,j,k = inverse.reshape(-1,3).T
        fig.add_mesh3d(x=a,y=b,z=d,i=i,j=j,k=k,color='#ced5db',lighting=light,
                       hoverinfo='skip',showlegend=False)
    if axes_on:
        points = xyz[:review.n[0]] if crop is None else None
        if crop is None:
            ids = np.arange(len(points))
            step = 2.2
        else:
            c,frame,r,tri = crop
            ids = np.unique(review.faces[0][tri])
            points = (review.xyz[ids]-c)@frame
            step = .22*r
        _,take = np.unique(np.floor(points/step),axis=0,return_index=True)
        take = take[review.direction['confidence'][ids[take]]>.35]
        vectors = review.direction['axis'][ids[take]]
        if crop is not None:
            vectors = vectors@frame
        offset = step*.34*vectors
        p = points[take]
        x,y,v = np.stack((p-offset,p+offset,np.full_like(p,np.nan)),1).reshape(-1,3).T
        fig.add_scatter3d(x=x,y=y,z=v,mode='lines',line=dict(color='white',width=4),
                          hoverinfo='skip',showlegend=False)
    invisible = dict(visible=False)
    camera = dict(eye=dict(x=0,y=0,z=1.28) if crop is not None else dict(x=1.3,y=1.1,z=.8),
                  up=dict(x=0,y=1,z=0) if crop is not None else dict(x=0,y=0,z=1),
                  projection=dict(type='orthographic'))
    fig.update_layout(height=530,margin=dict(l=0,r=5,t=10,b=0),paper_bgcolor='#f6f7fa',
               scene=dict(xaxis=invisible,yaxis=invisible,zaxis=invisible,camera=camera,
                          aspectmode='data',dragmode='orbit',bgcolor='#f6f7fa'))
    return fig


def viewer(root, names, *, initial, patch):
    """Rotatable view and a matched pair of local panels at native resolution."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    from IPython.display import display

    choice = w.Dropdown(options=[(n.split('day4p5_')[-1],n) for n in names],value=initial,
                        layout=w.Layout(width='155px'))
    side = w.ToggleButtons(options=['basal','apical'])
    scope = w.Dropdown(options=[('Local · full detail',2),('Whole · preview',1),('Whole · full detail',3)],
                       layout=w.Layout(width='200px'))
    location = w.Dropdown(description='Patch',style={'description_width':'40px'},layout=w.Layout(width='148px'))
    zoom = w.FloatSlider(min=.5,max=1.8,step=.1,value=1.,continuous_update=False,
                         description='Radius ×',readout_format='.1f',layout=w.Layout(width='245px'))
    arrows = w.Checkbox(value=False,description='Broad direction',indent=False,layout=w.Layout(width='160px'))
    jump = w.Dropdown(options=[('Jump to…',None),('Most change','change'),('Most bridging','recovery'),
                              ('Most ripples','ripples'),('Most gaps','interruptions')],
                      layout=w.Layout(width='160px'))
    options = [(label,key) for key,label in LABELS.items()]
    left = w.Dropdown(options=options,value='original',description='Left',style={'description_width':'36px'})
    right = w.Dropdown(options=options,value='selected',description='3D + right',style={'description_width':'75px'})
    scene,status,pair = go.FigureWidget(),w.HTML(),w.Output()
    view = None
    busy = False
    last = None

    def show(change=None):
        nonlocal last
        if busy:
            return
        local = scope.value==2
        crop = view.crop(location.value,zoom.value)
        pos = (choice.value,side.value,scope.value,location.value if local else None)
        replot = change is None or change['owner'] is not left
        if replot:
            fig = figure(view,right.value,crop if local else None,cap=min(2,scope.value),axes_on=arrows.value)
            if pos==last:
                fig.update_layout(scene_camera=scene.layout.scene.camera.to_plotly_json())
            fig.update_layout(uirevision=str(pos))
            with scene.batch_update():
                scene.data = ()
                scene.add_traces(fig.data)
                scene.update_layout(fig.layout)
            last = pos
        label = 'Full local detail' if local else ('Whole surface at most one subdivision' if scope.value==1
                                                  else 'Whole surface at native resolution')
        status.value = (f'<b>{view.name} · {view.side} · {LABELS[right.value]}</b> &nbsp; {label} · '
                        f'{len(scene.data[0].x):,} sites. Local pair below at patch {location.value}.')
        with pair:
            pair.clear_output(wait=True)
            image = gallery(view,[location.value],(left.value,right.value),zoom=zoom.value,
                            size=4.2,axes_on=(right.value,) if arrows.value else ())
            display(image)
            plt.close(image)

    def select(change=None):
        nonlocal view,busy
        busy = True
        try:
            view = Review(Path(root)/choice.value/side.value)
            location.options = [int(i) for i in view.loc['ids']]
            location.value = patch if change is None else view.suggest(count=1)[0]
        finally:
            busy = False
        show()

    def move(change):
        if change['new']:
            location.value = view.suggest(change['new'],1)[0]
            jump.value = None

    for control in (choice,side):
        control.observe(select,names='value')
    for control in (left,right,location,scope,arrows,zoom):
        control.observe(show,names='value')
    jump.observe(move,names='value')
    select()
    box = w.VBox([w.HBox([choice,side,scope]),w.HBox([location,jump,zoom,arrows]),
                  w.HBox([left,right]),status,scene,pair])
    return box,dict(choice=choice,side=side,location=location,jump=jump,scope=scope,zoom=zoom,
                    arrows=arrows,left=left,right=right,scene=scene,status=status)


def profiles_plot(root,names):
    """Mean transverse intensity at identical bright locations, before and after."""
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,len(names),squeeze=False,layout='constrained',figsize=(12,6))
    for row,side in enumerate(('basal','apical')):
        for col,name in enumerate(names):
            p = Path(root)/name/side
            curves = read(p/'curves.npz')
            t = curves['distance']
            ax = axes[row,col]
            for color,label in (('#ab4326','Broad'),('#135b87','Narrow')):
                mean = curves[label.lower()]
                for k,style,stage in ((0,'--','dense'),(1,'-','corrected')):
                    ax.plot(t,mean[:,k],style,color=color,label=f'{label} · {stage}')
            if row==0:
                ax.set_title(name.split('day4p5_')[-1])
            if col==0:
                ax.set_ylabel(side.capitalize()+'   ·   local intensity')
            if row==1:
                ax.set_xlabel('Across the line (µm)')
            ax.spines[['right','top']].set_visible(False)
    axes[0,-1].legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
    return fig
