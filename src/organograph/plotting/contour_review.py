"""Fixed-camera comparisons of fitted basal edges and local contrast."""
import numpy as np
from . import refit_review as review


class Surface(review.Surface):
    def __init__(self, reader, name):
        path = reader.previous.field_dir(name,'basal')
        super().__init__(path,path/'locations.npz')
        with np.load(reader.OUT/name/'signal.npz') as info:
            self.boosted = info['image']
        camera = reader.cameras(name)
        self.camera = camera
        nearest = self.tree.query(camera[list('xyz')].to_numpy())[1]
        normal = self.outward[nearest]
        normal /= np.linalg.norm(normal,axis=1)[:,None]
        axis = np.eye(3)[np.argmin(abs(normal),axis=1)]
        x = np.cross(axis,normal)
        x /= np.linalg.norm(x,axis=1)[:,None]
        self.loc = dict(ids=camera.location.to_numpy(),owner=nearest,center=self.tree.data[nearest],
                        basis=np.stack([x,np.cross(normal,x)],axis=2),radius=np.full(len(x),10.))

    def field(self,key):
        if key=='boosted':
            return self.boosted
        return super().field(key)



def viewer(reader, initial, location='727/802'):
    """Rotate a single camera and compare stages without moving it."""
    import ipywidgets as w
    import plotly.graph_objects as go
    from IPython.display import display

    reference_key = getattr(reader,'BASE',('38','balanced'))
    reference_id = '38' if reference_key[0]=='38' else '39'
    choice = w.Dropdown(options=[(n.split('day4p5_')[-1],n) for n in reader.NAMES],
                        value=initial,description='Organoid')
    stage = w.Dropdown(options=list(reader.VARIANTS.items()),description='Fit',
                       layout=w.Layout(width='395px'))
    image = w.Dropdown(options=[('Local gain','boosted'),('Notebook 38','selected'),
                       ('Before sharpening','dense'),('First half','early'),('Second half','late')],
                       description='Bcat')
    scope = w.Dropdown(options=[('Local · full detail',2),('Whole surface',0),('Whole · finer',1)],
                       description='View')
    view = w.Dropdown(description='Old ID',layout=w.Layout(width='320px'))
    zoom = w.FloatSlider(description='Radius (µm)',value=11,min=5,max=26,step=1,continuous_update=False)
    toggles = [w.Checkbox(value=i==0,description=k,indent=False,layout=w.Layout(width='155px'))
               for i,k in enumerate(['Boundaries',f'Overlay {reference_id}','Nuclei','Flag conflicts'])]
    scene = go.FigureWidget()
    status = w.HTML()
    state = dict(busy=False,location=None)

    def show(change=None):
        if state['busy']:
            return
        mesh = state['mesh']
        target = view.value if scope.value==2 else None
        pos = (choice.value,target,zoom.value if target is not None else None)
        v,k = stage.value
        rec = reader.result(choice.value,v,k)
        opts = dict(patch=target,cap=scope.value,zoom=zoom.value/10,key=image.value)
        fig = review.figure(mesh,rec,**opts,edges=toggles[0].value,
                            nuclei=toggles[2].value,flags=toggles[3].value)
        if toggles[1].value and (v,k)!=reference_key:
            old = review.figure(mesh,reader.reference(choice.value),**opts,nuclei=False,flags=False)
            lines = next(t for t in old.data if t.name=='Boundaries')
            lines.update(line=dict(color='#ff8454',width=3),opacity=.8,name=reference_id+' · reference')
            fig.add_trace(lines)
        if pos==state['location']:
            fig.update_layout(scene_camera=scene.layout.scene.camera.to_plotly_json())
        fig.update_layout(uirevision=str(pos))
        with scene.batch_update():
            scene.data = ()
            scene.add_traces(fig.data)
            scene.update_layout(fig.layout)
        state['location'] = pos
        s = reader.previous.stats(rec)
        reg = reader.previous.read(reader.OUT/choice.value/'registration_auto.json')['label']
        kind = 'Full assignment from 38' if k=='balanced' else 'First matching pass'
        focus = ''
        if target and 'kind' in mesh.camera:
            item = mesh.camera.loc[mesh.camera.location==target].iloc[0]
            note = '' if item.complete else ' · only patch 211 present'
            focus = f'<b>{item.kind.title()} · {target}{note}</b><br>'
        status.value = (focus+f"<b>{mesh.name} · {kind}</b> · Whole surface · {s['patches']} patches · "
                        f"{s['vacant']} vacant · {s['multi']} with multiple nuclei · "
                        f"{s['assigned']} / {s['nuclei']} assigned<br>{reg}")

    def reset(change=None):
        state['busy'] = True
        state['mesh'] = mesh = Surface(reader,choice.value)
        ids = list(mesh.loc['ids'])
        view.options = ids
        view.value = location if location in ids else ids[0]
        state['busy'] = False
        show()

    choice.observe(reset,names='value')
    for control in (stage,scope,image,view,zoom,*toggles):
        control.observe(show,names='value')
    reset()
    display(w.VBox([w.HBox([choice,view]),w.HBox([stage,image]),w.HBox([scope,zoom]),
                    w.HBox(toggles),status,scene]))
    return dict(name=choice,stage=stage,scope=scope,location=view,scene=scene,toggles=toggles,image=image)


def compare(reader, name, views, *, stages=None, radius=11., key='boosted', points=False):
    """Matched orthographic crops with shared field limits and 2 µm bars."""
    if stages is None:
        stages = {'38 · final':('38','balanced'),'39 · initial fit':reader.PREFERRED}
    records = {label:reader.result(name,*key_) for label,key_ in stages.items()}
    return review.gallery(Surface(reader,name),views,records,zoom=radius/10.,key=key,
                          points=points,flags=False)


def atlas(reader,name,path):
    """Printable review of all requested locations with a shared 2 µm scale."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    mesh = Surface(reader,name)
    ids = list(mesh.loc['ids'])
    fits = {'38 · final':reader.reference(name),
            '39 · initial fit':reader.result(name,*reader.PREFERRED)}
    with PdfPages(path) as output:
        for i in range(0,len(ids),4):
            group = ids[i:i+4]
            fig = review.gallery(mesh,group,fits,zoom=1.1,key='boosted',points=False,flags=False)
            fig.suptitle(f'{mesh.name}   /   Basal Bcat     ·     22 µm views     ·     2 µm bars     ·     {i//4+1}',
                         fontsize=12)
            for ax,loc in zip(np.array(fig.axes).reshape(len(group),3)[:,0],group):
                ax.set_ylabel(loc,fontsize=9)
            output.savefig(fig,dpi=130)
            plt.close(fig)


def _marked_gallery(mesh, views, fits, *, radius=10., points=False):
    """Mark the requested side or perimeter only in the reference column."""
    from matplotlib.collections import LineCollection
    fig = review.gallery(mesh,views,fits,zoom=radius/10.,key='boosted',points=points,flags=False)
    old = next(iter(fits.values()))
    pairs = review._edges(old)[0]
    complete = mesh.camera.set_index('location').complete
    axes = np.array(fig.axes).reshape(len(views),len(fits)+1)
    for row,location in zip(axes,views):
        ids = list(map(int,location.split('/')))
        mask,lines,_,_ = review._local(mesh,old,mesh.crop(location,radius/10.))
        if not complete.at[location]:
            row[0].set_ylabel(f'{mesh.name} · {location} · only 211 present',fontsize=9)
        count = len(ids) if complete.at[location] else 1
        highlight = np.isin(pairs[mask],ids).sum(1)==count
        row[1].add_collection(LineCollection(lines[highlight,:,:2],colors='#ff8454',
                                             linewidths=1.35,capstyle='round',zorder=3))
    return fig


def repairs(reader,name,views,*,radius=10.,points=False):
    """Show old physical locations even when the new topology has different IDs."""
    fits = {'39 · flagged in orange':reader.reference(name),
            '40 · revised':reader.result(name,*reader.PREFERRED)}
    return _marked_gallery(Surface(reader,name),views,fits,radius=radius,points=points)


def repair_atlas(reader,name,path):
    """Pair every notebook 39 flag with a view of the same location after repair."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    mesh = Surface(reader,name)
    fits = {'39 · flagged in orange':reader.reference(name),
            '40 · revised':reader.result(name,*reader.PREFERRED)}
    with PdfPages(path) as output:
        for kind,frame in mesh.camera.groupby('kind',sort=False):
            radius = 16. if kind=='region' else 10.
            for start in range(0,len(frame),4):
                locations = frame.location.iloc[start:start+4].tolist()
                fig = _marked_gallery(mesh,locations,fits,radius=radius)
                fig.suptitle(f'{mesh.name}    /    {kind.title()}    ·    {2*radius:g} µm views    ·    2 µm bars',
                             fontsize=12)
                output.savefig(fig,dpi=120)
                plt.close(fig)
