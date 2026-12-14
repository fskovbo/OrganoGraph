"""Linked Bcat surface comparisons and per-vertex depth diagnostics."""
from types import SimpleNamespace
import numpy as np

from .binarization import link_surface_cameras
from .meshes import plot_organoid_mesh


METHODS = {'fixed':'Fixed 3–5 µm', 'contrast':'Local contrast', 'ridge':'Ridge-guided'}
FIELDS = {'equalized':'Processed Bcat', 'mean':'Raw mean', 'start':'Starting depth',
          'confidence':'Confidence', 'fallback':'Fixed fallback', 'difference':'Change from fixed mean',
          'relative':'Local contrast (%)'}
COLORS = {'fixed':'#596779', 'contrast':'#007f87', 'ridge':'#be5520'}


def _field(record, mode, field):
    a = record['fields'][mode]
    limits = record['color_limits']
    if field in ('equalized','mean'):
        return a[field],*limits,'Viridis','Intensity'
    if field=='difference':
        span = .25*(limits[1]-limits[0])
        return a['mean']-record['fields']['fixed']['mean'],-span,span,'RdBu_r','Δ mean'
    if field=='relative':
        return relative_contrast(a),0.,100.,'Cividis','%'
    if field=='start':
        grid = record['diagnostic']['starts_um']
        return a[field],grid[0],grid[-1],'Plasma','µm'
    if field=='confidence':
        return a[field],0.,1.,'Cividis','Score'
    if field=='fallback':
        return a[field].astype(float),0.,1.,[[0,'#274967'],[.499,'#274967'],[.5,'#ffb74e'],[1,'#ffb74e']],'Fallback'
    raise ValueError(f'Unknown field {field}')


def relative_contrast(field):
    """Local raw P90–P10 spread as a percentage of P90, before gain."""
    high = field['signal_reference']
    return np.divide(100*field['local_contrast'], high, out=np.full_like(high,np.nan), where=high>0)


def _panel(record, mode, field, side, *, methods=METHODS, fields=FIELDS, get_field=_field):
    import plotly.graph_objects as go
    result = record['fields'][mode]
    values,lo,hi,scale,unit = get_field(record,mode,field)
    mesh = record['mesh']
    observed = (np.isfinite(result['mean']) & np.isfinite(values))[mesh.f].all(axis=1)
    base = plot_organoid_mesh(SimpleNamespace(v=mesh.v,f=mesh.f[observed]),
        np.nan_to_num(values,nan=lo),backend='plotly',center_at_zero=False,
        colorscale=scale,vmin=lo,vmax=hi)
    xyz = dict(zip('xyz',mesh.v.astype(np.float32).T))
    lighting = dict(ambient=1.,diffuse=0.,specular=0.,fresnel=0.)
    # Keep hover values one-dimensional. Nested arrays expand into large JSON
    # lists in VS Code, and any missing samples there break strict serialization.
    binary = field in ('fallback', 'depth_fallback')
    hover = np.where(values, 'Yes', 'No') if binary else np.char.mod('%.2f', values)
    colorbar = dict(title=unit,x=.44 if side==0 else .99,len=.69,thickness=12,tickmode='auto')
    if binary:
        colorbar.update(tickmode='array',tickvals=[0,1],ticktext=['No','Yes'])
    label = methods[mode]+' · '+fields[field]
    # Plotly skips equal-valued array updates even if their dtype changes.
    # Construct with 32-bit indices so ipywidgets can transmit binary buffers.
    trace = go.Mesh3d(**{k: v for k,v in base.data[0].to_plotly_json().items()
                         if k not in ('x','y','z','i','j','k','intensity')})
    faces = dict(zip('ijk',mesh.f[observed].astype(np.int32).T))
    trace.update(**xyz,**faces,intensity=np.nan_to_num(values,nan=lo).astype(np.float32),
        lighting=lighting,customdata=np.arange(len(mesh.v),dtype=np.int32),text=hover,
        name=label,showlegend=False,colorbar=colorbar,
        hovertemplate='Vertex %{customdata}<br>'+fields[field]+' %{text}<extra></extra>')
    ids,bad = np.unique(mesh.f[~observed],return_inverse=True)
    bad = bad.reshape(-1,3)
    coords = dict(zip('xyz',mesh.v[ids].astype(np.float32).T))
    missing = go.Mesh3d(**coords,i=bad[:,0],j=bad[:,1],k=bad[:,2],lighting=lighting,
                        color='#b6bdc7',showscale=False,visible=bool(len(bad)),showlegend=False,
                        hovertemplate='Missing measurement<extra></extra>')
    return trace,missing,base.layout.scene.to_plotly_json()


def plot_projection_pair(record, left=('fixed','equalized'), right=('ridge','equalized'), *, panel=_panel):
    from plotly.subplots import make_subplots
    panels = [panel(record,*options,i) for i,options in enumerate((left,right))]
    fig = make_subplots(rows=1,cols=2,specs=[[{'type':'scene'}]*2],horizontal_spacing=.09,
                        subplot_titles=[t.name for t,_,_ in panels])
    for i,(trace,missing,scene) in enumerate(panels):
        fig.add_trace(trace,row=1,col=i+1)
        fig.add_trace(missing,row=1,col=i+1)
        scene.update(uirevision='adaptive-camera')
        fig.update_layout(**{('scene' if i==0 else 'scene2'):scene})
    fig.update_layout(template='plotly_white',height=590,autosize=True,margin=dict(l=5,r=80,t=48,b=5),
                      uirevision='adaptive-camera',showlegend=False)
    return fig


def projection_comparison_widget(records, initial_organoid='day4p5_A06_31', *,
                                 methods=METHODS, field_options=FIELDS, panel=_panel):
    """Keep both cameras and the intensity scale fixed across field changes."""
    import ipywidgets as w
    import plotly.graph_objects as go
    organoid = w.Dropdown(options=list(records),value=initial_organoid,description='Organoid')
    def menu(options, key, width):
        return w.Dropdown(options=[(label,k) for k,label in options.items()],value=key,
                          layout={'width':width})
    modes = [menu(methods,k,'165px') for k in (next(iter(methods)),next(reversed(methods)))]
    fields = [menu(field_options,'equalized','198px') for _ in range(2)]
    buttons = [w.Button(description=name,layout={'width':'105px'}) for name in ('High z','Low z','Reset view')]
    fig = go.FigureWidget(plot_projection_pair(records[organoid.value],
        *[(mode.value, field.value) for mode, field in zip(modes,fields)], panel=panel))
    link_surface_cameras(fig)
    default_camera = fig.layout.scene.camera.to_plotly_json()

    def update(change):
        record = records[organoid.value]
        with fig.batch_update():
            for i in range(2):
                if change['owner'] not in (organoid,modes[i],fields[i]):
                    continue
                trace,missing,_ = panel(record,modes[i].value,fields[i].value,i)
                # Update the gray mesh as well if a field changes data coverage.
                current = fig.data[2*i+1]
                same_mask = all(np.array_equal(current[k],missing[k]) for k in 'xyzijk')
                if change['owner'] is organoid or not same_mask:
                    fig.data[2*i].update(trace.to_plotly_json(),overwrite=True)
                    fig.data[2*i+1].update(missing.to_plotly_json(),overwrite=True)
                else:
                    keys = ['intensity','colorscale','cmin','cmax','colorbar','name','text','hovertemplate']
                    fig.data[2*i].update({k:trace[k] for k in keys},overwrite=True)
                fig.layout.annotations[i].text = trace.name

    def orient(button):
        if button is buttons[2]:
            camera = default_camera
        else:
            camera = dict(eye=dict(x=0,y=0,z=1.75 if button is buttons[0] else -1.75),
                          up=dict(x=0,y=1,z=0),center=dict(x=0,y=0,z=0))
        with fig.batch_update():
            fig.layout.scene.camera = camera
            fig.layout.scene2.camera = camera

    for control in [organoid,*modes,*fields]:
        control.observe(update,names='value')
    for button in buttons:
        button.on_click(orient)
    boxes = [w.HBox([w.HTML('<b>'+label+'</b>'),modes[i],fields[i]]) for i,label in enumerate(('Left','Right'))]
    controls = w.Box(boxes,layout={'justify_content':'space-between','flex_flow':'row wrap'})
    ui = w.VBox([w.HBox([organoid,*buttons]),controls,fig])
    return ui,dict(figure=fig,organoid=organoid,modes=modes,fields=fields,buttons=buttons)


def _example(record):
    """Pick a supported vertex with a sizable difference from the reference."""
    ridge = record['fields']['ridge']
    return int(np.argmax(abs(ridge['start']-3.)*ridge['confidence']))


def _profile_plot(record, i):
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go
    diag = record['diagnostic']
    starts = diag['starts_um']
    observed = record['offsets'] <= starts[-1]+2.
    fig = make_subplots(rows=1,cols=2,horizontal_spacing=.13,
        subplot_titles=['Normal profile and integration bands','Neighborhood scores before smoothing'])
    fig.add_trace(go.Scatter(x=record['offsets'][observed],y=record['profiles'][i,observed],
        mode='lines+markers',line=dict(color='#445870',width=2),marker=dict(size=4),showlegend=False,
        hovertemplate='%{x:.2f} µm · %{y:.1f}<extra></extra>'),row=1,col=1)
    for j,(key,label) in enumerate(METHODS.items()):
        m = record['fields'][key]
        d = m['start'][i]
        suffix = ' (fallback)' if m['fallback'][i] else ''
        fig.add_shape(type='line',x0=d,x1=d+2.,y0=1.04+j*.055,y1=1.04+j*.055,
                      xref='x',yref='y domain',line=dict(color=COLORS[key],width=7))
        if key=='fixed':
            fig.add_vline(x=3.,line=dict(dash='dot',color=COLORS[key]),row=1,col=2,exclude_empty_subplots=False)
        else:
            score = diag[key+'_score'][i]
            fig.add_trace(go.Scatter(x=starts,y=score,mode='lines+markers',showlegend=False,
                name=label,line=dict(color=COLORS[key]),hovertemplate='%{x:.2f} µm · %{y:.3f}<extra></extra>'),row=1,col=2)
        fig.add_trace(go.Scatter(x=[None],y=[None],mode='lines',line=dict(width=5,color=COLORS[key]),
            name=f'{label} · {d:.2f}–{d+2:.2f} µm{suffix}'),row=1,col=1)
    fig.update_xaxes(title_text='Depth (µm)',range=[0,starts[-1]+2],row=1,col=1)
    fig.update_xaxes(title_text='Candidate start (µm)',range=[starts[0]-.2,starts[-1]+.2],row=1,col=2)
    fig.update_yaxes(title_text='Bcat intensity',row=1,col=1)
    fig.update_yaxes(title_text='Score',row=1,col=2)
    for a in fig.layout.annotations:
        a.y=1.18
    fig.update_layout(height=395,template='plotly_white',margin=dict(l=50,r=20,t=75,b=100),
                      legend=dict(orientation='h',x=.5,xanchor='center',y=-.3))
    return fig


def depth_inspector(records, comparison):
    """Read the selected organoid from the linked surface viewer."""
    import ipywidgets as w
    import plotly.graph_objects as go
    organoid = comparison['organoid']
    record = records[organoid.value]
    vertex = w.BoundedIntText(value=_example(record),min=0,max=len(record['mesh'].v)-1,description='Vertex')
    fig = go.FigureWidget(_profile_plot(record,vertex.value))
    label = w.HTML()
    details = w.HTML()
    def update(change=None):
        record = records[organoid.value]
        if change and change['owner'] is organoid:
            vertex.max = len(record['mesh'].v)-1
            vertex.value = _example(record)
        i = vertex.value
        label.value = f"{organoid.value} · z = {record['mesh'].v[i,2]:.1f} µm"
        rows = []
        for key, name in METHODS.items():
            field = record['fields'][key]
            values = [field[k][i] for k in ('mean','equalized','background','local_contrast','confidence')]
            numbers = ''.join(f'<td>{x:.2f}</td>' if np.isfinite(x) else '<td>—</td>' for x in values)
            rows.append(f'<tr><th>{name}</th>{numbers}</tr>')
        details.value = (
            '<table><tr><th>Projection</th><th>Raw mean</th><th>Processed</th>'
            '<th>Background</th><th>Spread</th><th>Confidence</th></tr>'
            + ''.join(rows) + '</table>')
        new = _profile_plot(record,i)
        with fig.batch_update():
            for old,t in zip(fig.data,new.data):
                old.update(t.to_plotly_json(),overwrite=True)
            fig.layout.shapes = new.layout.shapes
            fig.layout.yaxis.autorange = fig.layout.yaxis2.autorange = True
    def click(trace,points,selector):
        if points.point_inds:
            vertex.value = points.point_inds[0]
    for trace in comparison['figure'].data[::2]:
        trace.on_click(click)
    organoid.observe(update,names='value')
    vertex.observe(update,names='value')
    update()
    return w.VBox([w.HBox([vertex,label]),fig,details]),dict(figure=fig,vertex=vertex)


def plot_depth_summary(records):
    """Distribution of adaptive starts over the measured area of each mesh."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig, axes = plt.subplots(1, len(records), figsize=(12, 3.6), sharey=True, squeeze=False)
    for ax, (name, record) in zip(axes[0], records.items()):
        starts = record['diagnostic']['starts_um']
        edges = np.arange(starts.min() - .125, starts.max() + .375, .25)
        for key in ('contrast', 'ridge'):
            field = record['fields'][key]
            measured = np.isfinite(field['mean'])
            weights = record['area'][measured]
            counts, _ = np.histogram(field['start'][measured], bins=edges, weights=weights)
            mass = counts / weights.sum()
            ax.stairs(mass, edges, color=COLORS[key], fill=True, alpha=.12)
            ax.stairs(mass, edges, color=COLORS[key], linewidth=1.8, label=METHODS[key])
        ax.axvline(3., linestyle=':', color=COLORS['fixed'], label='Fixed start')
        ax.set_title(name.removeprefix('day4p5_'), loc='left', weight='bold')
        ax.set_xlabel('Starting depth (µm)')
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 4, 5, 10]))
        ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
    axes[0, 0].set_ylabel('Share of observed area')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc='upper center', ncol=3)
    fig.tight_layout(rect=(0, 0, 1, .9))
    return fig
