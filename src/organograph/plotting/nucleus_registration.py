"""Inspect registration and adjudication in image coordinates, in microns."""
import numpy as np
from scipy.ndimage import map_coordinates

from .two_surfaces import basal_pairs_widget


def registration_map(scans):
    """Show spatial variation and the reverse-shift control on a shared scale."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,len(scans),figsize=(4*len(scans)+1,4.35), squeeze=False,
                             layout='constrained')
    for ax, (name,d) in zip(axes[0],scans.items()):
        x = d['xy']
        r = (x[1]-x[0])/2
        plane = d['contrast'][:,:,np.argmin(abs(d['z']))]
        m = ax.imshow(plane.T,origin='lower',extent=(x[0]-r,x[-1]+r,x[0]-r,x[-1]+r),
                      cmap='magma',vmin=-.12,vmax=.37)
        ax.scatter(*d['block_best'][:,:2].T,s=32,facecolor='none',edgecolor='white',lw=1.)
        ax.scatter(0,0,s=70,marker='+',color='white',linewidth=2)
        ax.scatter(*d['offsets'][1,:2],s=95,marker='x',color='#00ffff',linewidth=2.4)
        ax.scatter(*d['offsets'][2,:2],s=32,marker='s',edgecolor='white',facecolor='none')
        ax.set(title=name.split('day4p5_')[-1], xlabel='X translation (µm)',ylabel='Y translation (µm)')
    fig.colorbar(m,ax=axes.ravel().tolist(),label='Relative Bcat depletion',shrink=.78)
    fig.suptitle('Bcat near measured nuclei · zero Z shift',weight='bold')
    return fig


def raw_section(images, scan, z, *, radius=.8):
    """Show both coordinate sets in the same physical slice, without fitting spots."""
    import matplotlib.pyplot as plt
    spacing = np.asarray(images['spacing_zyx'])[::-1]
    origin = np.asarray(images['origin_xyz'])
    points = scan['measured']
    offset = scan['offsets'][1]
    depth = origin[2]+spacing[2]*z
    fig,axes = plt.subplots(1,2,figsize=(12,5.7),layout='constrained',sharex=True,sharey=True)
    for ax, ch in zip(axes,('image','dapi')):
        data = images[ch][z]
        x,y = origin[:2]-.5*spacing[:2]
        width,height = data.shape[::-1]*spacing[:2]
        ax.imshow(data,extent=(x,x+width,y+height,y),cmap='gray',vmin=0,
                  vmax=max(1.,np.percentile(data,99.8)))
        for xyz,label,color,marker in [(points,'Measured','#ffaf3d','o'),
                                       (points+offset,'Translated','#28f1f8','+')]:
            use = abs(xyz[:,2]-depth)<=radius
            ax.scatter(*xyz[use,:2].T,s=48,marker=marker,lw=1.5,label=label,
                       **(dict(edgecolors=color,facecolors='none') if marker=='o' else dict(color=color)))
        ax.set(title='Raw Bcat' if ch=='image' else 'Raw DAPI',xlabel='X (µm)',ylabel='Y (µm)')
    axes[0].legend(loc='upper left',facecolor='#161622',labelcolor='white',framealpha=.86)
    fig.suptitle(f'{scan["registration"]}   ·   Z = {depth:.1f} ± {radius:g} µm',fontsize=12)
    return fig


def registration_viewer(scans, loader, initial):
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display
    name = w.Dropdown(options=list(scans),value=initial,description='Organoid')
    z = w.IntSlider(continuous_update=False,description='Slice')
    out = w.Output()
    state = {}
    def draw(change=None):
        if state.get('busy'):
            return
        fig = raw_section(state['volume'],scans[name.value],z.value)
        with out:
            out.clear_output(wait=True)
            display(fig)
        plt.close(fig)
    def switch(change=None):
        state.update(busy=True,volume=loader(name.value))
        z.max = state['volume']['image'].shape[0]-1
        z.value = z.max//2
        state['busy'] = False
        draw()
    switch()
    name.observe(switch,names='value')
    z.observe(draw,names='value')
    return w.VBox([w.HBox([name,z]),out]),dict(name=name,z=z)


def compare_widget(runs, initial, *, selected=(False,False,False)):
    """Switch cached computations in place while preserving a rotated overview."""
    import ipywidgets as w
    start = runs[selected]
    panel, controls = basal_pairs_widget(start,initial=initial)
    reg = w.Checkbox(value=selected[0],description='Translate measured XYZ',indent=False,
                     disabled=not any(k[0] for k in runs),layout={'width':'230px'})
    deep = w.Checkbox(value=selected[1],description='Track beyond 20 µm',indent=False,
                      layout={'width':'210px'})
    volume = w.Checkbox(value=selected[2],description='3D Bcat review',indent=False)
    label = w.HTML()
    controls.update(registration=reg,deep=deep,volume=volume,notice=label)
    def change(event=None):
        key = reg.value,deep.value,volume.value
        records = runs[key]
        active = records[controls['name'].value]
        color = '#b9431a' if reg.value else '#246c66'
        label.value = (f'<b style="color:{color}">{active["registration"].label}</b>'
                       f' &nbsp; · &nbsp; Deep tracking {"ON" if deep.value else "OFF"}'
                       f' &nbsp; · &nbsp; 3D Bcat review {"ON" if volume.value else "OFF"}')
        if event is not None:
            controls['refresh'](records)
        controls['figure'].update_layout(
            title=dict(text=active['registration'].label, x=.03, font=dict(size=14,color=color)),
            margin_t=42)
    for widget in (reg,deep,volume):
        widget.observe(change,names='value')
    change()
    return w.VBox([label,w.HBox([reg,deep,volume],layout={'flex_flow':'row wrap'}),panel]),controls


def pair_section(record, row, volume):
    """Section through two nuclei and the local through-tissue direction."""
    import matplotlib.pyplot as plt
    ids = [row['first'],row['second']]
    a,b = record['apical_before']['nuclei_xyz'][ids]
    center = (a+b)*.5
    width = np.linalg.norm(b-a)
    u = (b-a)/max(width,1.e-6)
    direction = row[['axis_x','axis_y','axis_z']].to_numpy(float)
    v = direction-u*(direction@u)
    if np.linalg.norm(v)<.01:
        tmp = np.eye(3)[np.argmin(abs(u))]
        v = tmp-u*(tmp@u)
    v = v/np.linalg.norm(v)
    y,x = np.mgrid[-7:7:135j,-12:12:235j]
    points = center+x[...,None]*u+y[...,None]*v
    coords = (points-volume['origin_xyz'])/volume['spacing_zyx'][::-1]
    field = map_coordinates(volume['image'],np.moveaxis(coords[...,::-1],-1,0),
                            order=1,output=float,cval=np.nan)
    fig,(ax,graph) = plt.subplots(1,2,figsize=(11,4.2),layout='constrained',width_ratios=(1.65,1))
    ax.imshow(field,origin='lower',extent=(-12,12,-7,7),cmap='gray',
              vmin=np.nanpercentile(field,2),vmax=np.nanpercentile(field,99.5))
    for k,j in enumerate(ids):
        x0 = (k-.5)*width
        ax.scatter(x0,0,edgecolors='#ffc845',facecolors='none',s=90,lw=1.6)
        ax.text(x0,.8,record['basal']['nuclei'].cell_id[j].split('_')[-1],ha='center',color='#ffc845')
    for key,color in [('lateral','#1fa9b7'),('stack','#d25b97')]:
        if row[key+'_score']<=0:
            continue
        angle = np.deg2rad(row[key+'_angle'])
        axis = direction if u@direction>=0 else -direction
        side = u-axis*(u@axis)
        side /= max(np.linalg.norm(side),1.e-6)
        n,t = (axis,side) if key=='stack' else (side,axis)
        normal = n*np.cos(angle)+t*np.sin(angle)
        d = np.array([-normal@v,normal@u])
        line = np.array([(row[key+'_position']-.5)*width,0.])+np.array([[-2.5],[2.5]])*d
        ax.plot(*line.T,lw=2,color=color,ls='-' if row.sheet==key else '--')
    ax.set(title=f'Bcat section · {row.advice}',xlabel='Along the nucleus pair (µm)',
           ylabel='Transverse position (µm)')
    keys = ['rise','fraction','coverage','score']
    for i,(label,color) in enumerate([('lateral','#1fa9b7'),('stack','#d25b97')]):
        graph.barh(np.arange(4)+.32*i,[row[label+'_'+k] for k in keys],height=.3,label=label,color=color)
    graph.set_yticks(np.arange(4)+.16,['Rise','Ray support','Coverage','Score'])
    graph.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.))
    graph.set_xlabel('Fraction or relative contrast')
    graph.spines[['top','right']].set_visible(False)
    fig.suptitle(record['registration'].label,fontsize=11)
    return fig



def sheet_viewer(runs,controls,loader):
    """Use the same organoid and ablation as the basal viewer."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display
    case = w.Dropdown(layout={'width':'540px'})
    output = w.Output()
    state = {}
    def draw(change=None):
        if state.get('busy'):
            return
        with output:
            output.clear_output(wait=True)
            if case.value is None:
                print('Enable 3D Bcat review above to inspect available pairs.')
                return
            record = state['record']
            row = record['basal']['sheets'].loc[case.value]
            fig = pair_section(record,row,loader(controls['name'].value))
            display(fig)
            plt.close(fig)
    def refresh(change=None):
        key = tuple(controls[k].value for k in ('registration','deep','volume'))
        record = runs[key][controls['name'].value]
        state.update(record=record,busy=True)
        choices = []
        if key[-1]:
            table = record['basal']['sheets']
            edits = record['basal']['volume_splits']
            accepted = edits[edits.accepted.eq(True)].parent
            for r in table.sort_values(['lateral_score','stack_score'],ascending=False).itertuples():
                status = 'New divider' if r.patch in accepted.values else r.advice
                where = f'patch {r.patch}' if r.patch>=0 else 'separate patches'
                choices.append((f'{status} · {where} · {r.first_id.split("_")[-1]} / {r.second_id.split("_")[-1]}',r.Index))
            choices.sort(key=lambda pair:not pair[0].startswith('New divider'))
        case.options = choices or [('No pair selected',None)]
        case.index = 0
        case.disabled = not choices
        state['busy'] = False
        draw()
    refresh()
    case.observe(draw,names='value')
    for key in ('name','registration','deep','volume'):
        controls[key].observe(refresh,names='value')
    return w.VBox([case,output]),case

