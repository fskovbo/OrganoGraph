"""Interactive inspection of nucleus assignments and local polygon changes."""
from copy import deepcopy
import numpy as np
from .bcat_fitting import plot_bcat_nuclei_alignment

STAGES={
    'containment':'1 · Initial patch occupancy',
    'locked':'2 · Locked safe assignments',
    'assigned':'3 · Keepers and neighboring-patch assignments',
    'final':'4 · Local refinement and final assignments',
    'unresolved':'5 · Unassigned nuclei and empty / conflicted patches',
    'changes':'6 · Changed boundaries',
    'shape':'7 · Additional shape splits and empty merges',
}
NUCLEUS_COLORS={
    'Locked safe':'#22dc9c','Retained':'#ffffff','Original position':'#ffaf45',
    'Neighbor assignment':'#36d9ff','Refinement':'#519bff','Very deep':'#b67bff',
    'Unassigned':'#ff365d','No projection (3D position)':'#bdbdbd',
}
PATCH_COLORS={'Fitted boundaries':'#dedee8','Locked boundaries':'#22dc9c',
    'Empty patches':'#ffb52e','Unresolved excess':'#ff365d','Modified patches':'#529fff'}


def _lines(segments):
    segments=np.asarray(segments).reshape(-1,2,3)
    return np.concatenate([segments,np.full((len(segments),1,3),np.nan)],axis=1).reshape(-1,3)


def _stage_arrays(record,stage):
    result=record['assignment'];table=result['nuclei'];initial=stage in ('containment','locked','assigned')
    data=result['initial_polygons'] if initial else result['final_polygons']
    if stage=='containment':
        assigned=table.initial_patch.to_numpy(int)
        positions=result['snapshots']['locked']['positions']
        method=np.where(assigned>=0,'retained in patch','unassigned')
    else:
        snapshot=result['snapshots'][stage if stage in ('locked','assigned') else 'final']
        assigned,positions,method=(snapshot[k] for k in ('assigned','positions','method'))
    return data,assigned,positions,method


def plot_nucleus_assignments(record,stage='final',*,point_size=4.,color_by='status',opacity=1.,
                             show_before=False,show_ignored=False):
    import plotly.graph_objects as go
    result=record['assignment'];table=result['nuclei'];n=record['nuclei']
    data,assigned,positions,method=_stage_arrays(record,stage)
    figure=plot_bcat_nuclei_alignment(record['mesh'],record['intensity'],n['projected_vertex_ids'],
        n['projection_distance_um'],cell_ids=n['cell_id'],color_limits=record['color_limits'],
        distance_limits=(0.,20.),point_size=point_size)
    figure.data=figure.data[:2];figure.layout.updatemenus=[]
    for trace in figure.data:trace.opacity=opacity
    projected=n['projected_vertex_ids']>=0
    deep=table.very_deep.to_numpy(bool)
    final=stage in ('final','unresolved','changes','shape')
    ignored=(table.ignored_deep_extra.to_numpy(bool) if final and 'ignored_deep_extra' in table
             else np.zeros(len(table),bool))
    projection=table.projection.iloc[0] if 'projection' in table else 'corrected'
    category=np.full(len(table),'Retained',dtype='<U40')
    category[np.asarray(method)=='locked safe']='Locked safe'
    category[np.asarray(method)=='original position']='Original position'
    category[np.char.startswith(np.asarray(method,dtype=str),'neighbor')]='Neighbor assignment'
    category[np.isin(method,['split','shape split','boundary adjustment'])]='Refinement'
    category[deep]='Very deep';category[assigned<0]='Unassigned';category[~projected]='No projection (3D position)'
    category[ignored]='Very deep'
    xyz=np.asarray(positions).copy();xyz[~projected]=n['nuclei_xyz'][~projected]
    custom=np.column_stack([np.asarray(n['cell_id'],object),assigned,method,n['projection_distance_um'],
        table.depth_ratio.to_numpy(),table.unassigned_reason.fillna('').to_numpy() if final else ['']*len(table)])
    # Undefined depth ratios for rejected projections must serialize as null.
    custom=np.array([[None if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v
        for v in row] for row in custom],dtype=object)
    colorbar_shown=False
    for label,color in NUCLEUS_COLORS.items():
        visible=(category==label)
        if not show_ignored:visible&=~ignored
        if stage=='unresolved':visible&=assigned<0
        points=xyz[visible]
        marker=dict(size=point_size+(1 if label=='Unassigned' else 0),color=color,
            line=dict(color='#202020',width=.7),symbol='diamond' if label in ('Very deep','No projection (3D position)') else 'circle')
        if color_by=='depth':
            show=bool(visible.any()) and not colorbar_shown;colorbar_shown|=show
            marker.update(color=n['projection_distance_um'][visible],colorscale='Reds',cmin=0,cmax=20,showscale=show,
                colorbar=dict(title='Original projection (µm)',x=1.01,y=.24,len=.42))
        figure.add_trace(go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode='markers',
            marker=marker,name=label,customdata=custom[visible],showlegend=bool(visible.any()),
            hovertemplate='Nucleus %{customdata[0]}<br>Patch %{customdata[1]}<br>%{customdata[2]}'
                '<br>Original depth: %{customdata[3]:.2f} µm<br>Depth / local median: %{customdata[4]:.2f}'
                '<br>%{customdata[5]}<extra></extra>'))
    locked=set(result['locked_cells'])
    counts={c:int(np.sum(assigned==c)) for c in data['cycles']}
    empty={c for c,count in counts.items() if not count}
    edits=result['proposals']
    if len(edits):edits=edits[edits.accepted & edits.kind.isin(['shape split','empty merge'])]
    if final:
        patches=result['patches'];excess=set(patches.loc[patches.unassigned_inside>0,'patch'])
        modified=set(patches.loc[patches.modified,'patch'])
        if stage=='shape':
            modified=(set(edits.parent)|set(edits.other)) if len(edits) else set()
            excess=set();empty=set()
    else:
        patches=result.get('initial_patches',result['patches'])
        initial_owner=table.initial_patch.to_numpy(int)
        excess={c for c in counts if np.sum((initial_owner==c)&((assigned<0) if stage!='containment' else True))>0}
        if stage=='containment':excess={c for c,count in counts.items() if count>1}
        modified=set()
    edges=data['edges'];groups={label:[] for label in PATCH_COLORS}
    for edge in edges.itertuples():
        cells={edge.cell_a,edge.cell_b}
        label='Unresolved excess' if cells&excess else 'Empty patches' if cells&empty else 'Modified patches' if cells&modified else 'Locked boundaries' if cells&locked and stage!='containment' else 'Fitted boundaries'
        groups[label].append(edge.edge_id)
    for label,color in PATCH_COLORS.items():
        selected=np.isin(data['segment_edge'],groups[label])
        if stage=='unresolved' and label not in ('Unresolved excess','Empty patches'):selected[:]=False
        segments=data['segments'][selected]
        if len(segments):
            normals=record['face_normals'][data['segment_faces'][selected]]
            segments=segments+.03*normals[:,None]
        points=_lines(segments)
        figure.add_trace(go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode='lines',
            line=dict(color=color,width=3 if label!='Fitted boundaries' else 1.5),name=label,
            showlegend=bool(len(points)),hoverinfo='skip'))
    # Patch markers use known interior points on the mesh. Hover is available
    # even when an empty patch has no nucleus to select.
    selected=patches.patch.isin(empty|excess|(modified if stage!='unresolved' else set()))
    selected&=patches.patch.isin(data['cycles'])
    diagnostic=patches[selected];points=diagnostic[['x','y','z']].to_numpy(float)
    details=diagnostic.reindex(columns=['sides','area_ratio','aspect','unassigned_inside','ignored_inside'])
    figure.add_trace(go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode='markers',
        marker=dict(size=5,symbol='square-open',color=['#ff365d' if c in excess else '#ffb52e' if c in empty else '#529fff' for c in diagnostic.patch]),
        customdata=np.column_stack([diagnostic.patch,[counts[c] for c in diagnostic.patch],details]),
        name='Patch diagnostics',showlegend=False,
        hovertemplate='Patch %{customdata[0]}<br>Nuclei at this stage: %{customdata[1]}'
            '<br>Sides: %{customdata[2]}<br>Area / neighboring median: %{customdata[3]:.2f}'
            '<br>Aspect ratio: %{customdata[4]:.2f}'+
            ('<br>Unresolved inside: %{customdata[5]}<br>Ignored deep extras: %{customdata[6]}' if final else '')+
            '<extra></extra>'))
    before=result['snapshots']['locked']['positions']
    moved=np.isfinite(before).all(axis=1)&(np.linalg.norm(before-positions,axis=1)>1e-6)&show_before
    points=before[moved]
    figure.add_trace(go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode='markers',
        marker=dict(size=point_size+1,color='white',symbol='circle-open'),name='Before reassignment',
        showlegend=bool(len(points)),customdata=n['cell_id'][moved],hovertemplate='Nucleus %{customdata}<extra></extra>'))
    old=result['initial_polygons'];old_keys=list(zip(old['edges'].corner_a,old['edges'].corner_b))
    new_keys=list(zip(result['final_polygons']['edges'].corner_a,result['final_polygons']['edges'].corner_b))
    old_xyz=dict(zip(old['corner_ids'],old['corners']))
    new_xyz=dict(zip(result['final_polygons']['corner_ids'],result['final_polygons']['corners']))
    moved_keys={e for e in set(old_keys)&set(new_keys) if any(not np.array_equal(old_xyz[k],new_xyz[k]) for k in e)}
    for label,geometry,keys,other,color in [('Removed boundaries',old,old_keys,set(new_keys),'#ff3eae'),
        ('Added boundaries',result['final_polygons'],new_keys,set(old_keys),'#22ffbe')]:
        if stage=='shape':
            kind='empty merge' if geometry is old else 'shape split'
            highlight={(r.corner_a,r.corner_b) for r in edits.itertuples() if r.kind==kind}
            mask=np.array([k in highlight for k in keys],bool)
        else:mask=np.array([k not in other or k in moved_keys for k in keys],bool)
        selected=mask[geometry['segment_edge']] if stage in ('changes','shape') else np.zeros(len(geometry['segments']),bool)
        segments=geometry['segments'][selected]
        if len(segments):segments=segments+.06*record['face_normals'][geometry['segment_faces'][selected]][:,None]
        points=_lines(segments)
        figure.add_trace(go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode='lines',
            line=dict(color=color,width=6),name=label,showlegend=bool(len(points)),hoverinfo='skip'))
    count_label='contained' if stage=='containment' else 'assigned'
    caption=(f"{int(np.sum(assigned>=0))} {count_label} · {int(np.sum((assigned<0)&projected&~ignored))} unmatched"
             f" · {int((~projected).sum())} unprojected · {len(empty)} empty patches")
    if final:caption+=f" · {int(ignored.sum())} deep extras ignored"
    if stage=='shape':
        splits=sum(r.kind=='shape split' for r in edits.itertuples())
        caption=f"{splits} added dividers in green · {len(edits)-splits} removed dividers in pink"
    figure.update_layout(title=dict(text=f"{record['name']} · {projection} · {STAGES[stage]}<br><sup>{caption}</sup>",x=.02),
        uirevision='nucleus-assignment',scene_uirevision='nucleus-assignment',
        legend=dict(x=0,y=.98,font=dict(size=10),bgcolor='rgba(255,255,255,.7)'))
    return figure


def nucleus_assignment_widget(records,initial_organoid='day4p5_A06_31'):
    import ipywidgets as widgets
    import plotly.graph_objects as go
    organoid=widgets.Dropdown(options=list(records),value=initial_organoid,description='Organoid:')
    modes=records[initial_organoid].get('assignments',{'corrected':None})
    projection=widgets.ToggleButtons(options=[(k.title(),k) for k in modes],description='Nuclei:')
    stage=widgets.Dropdown(options=[(v,k) for k,v in STAGES.items()],value='final',description='Stage:',layout={'width':'580px'})
    color=widgets.ToggleButtons(options=[('Assignment status','status'),('Projection depth','depth')],value='status')
    size=widgets.FloatSlider(value=4,min=1,max=8,step=.5,description='Point size:',continuous_update=False)
    opacity=widgets.FloatSlider(value=1,min=.2,max=1,step=.1,description='Mesh opacity:',continuous_update=False)
    before=widgets.Checkbox(value=False,description='Show positions before reassignment',indent=False)
    ignored=widgets.Checkbox(value=False,description='Show ignored deep extras',indent=False)
    def selected_record():
        record=records[organoid.value]
        if 'assignments' in record:return dict(record,assignment=record['assignments'][projection.value])
        return record
    figure=go.FigureWidget(plot_nucleus_assignments(selected_record()))
    def update(change=None):
        new=plot_nucleus_assignments(selected_record(),stage.value,point_size=size.value,
            color_by=color.value,opacity=opacity.value,show_before=before.value,show_ignored=ignored.value)
        layout=new.layout.to_plotly_json();layout['scene']['camera']=deepcopy(figure.layout.scene.camera.to_plotly_json())
        with figure.batch_update():
            for old,trace in zip(figure.data,new.data):
                data=trace.to_plotly_json();data.setdefault('customdata',None);old.update(data,overwrite=True)
            figure.update_layout(layout)
    for control in (organoid,projection,stage,color,size,opacity,before,ignored):control.observe(update,names='value')
    return widgets.VBox([widgets.HBox([organoid,projection]),stage,widgets.HBox([color,size]),
                         widgets.HBox([opacity,before,ignored]),figure]),dict(
        organoid=organoid,projection=projection,stage=stage,color=color,size=size,opacity=opacity,
        before=before,ignored=ignored,figure=figure)


def write_assignment_html(record,path,*,initial_stage='final'):
    """Offline browser viewer with one WebGL scene, independent of VS Code/Jupyter."""
    import json
    from pathlib import Path
    import plotly.io as pio
    from plotly.utils import PlotlyJSONEncoder
    if initial_stage not in STAGES:raise ValueError('Unknown assignment stage')
    first=plot_nucleus_assignments(record,initial_stage,show_before=True)
    first.data[16].visible=False
    payload={}
    def plain(value):
        if isinstance(value,np.ndarray):return plain(value.tolist())
        if isinstance(value,np.generic):return plain(value.item())
        if isinstance(value,float):return round(value,5) if np.isfinite(value) else None
        if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [plain(v) for v in value]
        return value
    for key in STAGES:
        fig=plot_nucleus_assignments(record,key,show_before=True)
        payload[key]=plain(dict(title=fig.layout.title.to_plotly_json(),
            traces=[t.to_plotly_json() for t in fig.data[2:]]))
    script="""
    const gd=document.getElementById('{plot_id}');
    const stages=__PAYLOAD__, names=__NAMES__;
    const base=gd.data.slice(0,2);
    const controls=document.createElement('div');
    controls.style='font:14px sans-serif;display:flex;flex-wrap:wrap;gap:16px;align-items:center;margin:12px;';
    gd.parentNode.insertBefore(controls,gd);
    function select(options,value){
      const el=document.createElement('select');
      Object.entries(options).forEach(([key,label])=>{const o=document.createElement('option');o.value=key;o.textContent=label;el.append(o);});
      el.value=value;controls.append(el);return el;
    }
    function slider(label,min,max,step,value){
      const wrap=document.createElement('label');wrap.textContent=label+' ';
      const el=document.createElement('input');el.type='range';Object.assign(el,{min,max,step,value});
      wrap.append(el);controls.append(wrap);return el;
    }
    const stage=select(names,__INITIAL__);
    const color=select({status:'Assignment status',depth:'Projection depth'},'status');
    const size=slider('Point size',1,8,.5,4), opacity=slider('Mesh opacity',.2,1,.1,1);
    const label=document.createElement('label'), before=document.createElement('input');before.type='checkbox';
    label.append(before,document.createTextNode(' Show positions before reassignment'));controls.append(label);
    const note=document.createElement('p');note.style='font:13px sans-serif;margin:12px;';
    note.textContent='The offline viewer includes all stages and requires WebGL. Ignored deep extras are hidden in the final stages.';
    gd.parentNode.insertBefore(note,gd);
    let queue=Promise.resolve();
    function draw(){
      const selection=stage.value, mode=color.value, pointSize=Number(size.value), alpha=Number(opacity.value), show=before.checked;
      queue=queue.then(async()=>{
        const state=stages[selection];
        const traces=JSON.parse(JSON.stringify(state.traces));
        let scaleShown=false;
        for(let i=0;i<8;i++){
          const t=traces[i];t.marker.size=pointSize+(t.name==='Unassigned'?1:0);
          if(mode==='depth'){
            const scale=t.x.length>0&&!scaleShown;scaleShown=scaleShown||scale;
            Object.assign(t.marker,{color:t.customdata.map(v=>v[3]),colorscale:'Reds',cmin:0,cmax:20,showscale:scale,
              colorbar:{title:{text:'Original projection (µm)'},x:1.01,y:.24,len:.42}});
          }
        }
        traces[14].visible=show;traces[14].marker.size=pointSize+1;
        const data=base.map(t=>Object.assign({},t,{opacity:alpha})).concat(traces);
        const scene=Object.assign({},gd.layout.scene);
        if(gd._fullLayout.scene&&gd._fullLayout.scene.camera)scene.camera=gd._fullLayout.scene.camera;
        await Plotly.react(gd,data,Object.assign({},gd.layout,{scene,title:state.title}),{displaylogo:false,scrollZoom:true,responsive:true});
      });
    }
    [stage,color,size,opacity,before].forEach(el=>el.addEventListener('change',draw));
    """
    script=script.replace('__PAYLOAD__',json.dumps(payload,cls=PlotlyJSONEncoder,allow_nan=False))
    script=script.replace('__NAMES__',json.dumps(STAGES)).replace('__INITIAL__',json.dumps(initial_stage))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pio.write_html(first,str(path),include_plotlyjs=True,full_html=True,post_script=script,
        config=dict(displaylogo=False,scrollZoom=True,responsive=True))
    return path


def plot_assignment_comparison(summary):
    """Fixed-polygon occupancy and final counts with identical scales for both inputs."""
    import matplotlib.pyplot as plt
    names=list(summary.organoid.unique())
    x=np.arange(len(names))
    fig,axes=plt.subplots(2,2,figsize=(10,5.6),layout='constrained')
    panels=[('initial_empty','Empty before assignment'),('initial_multiple','Multiple nuclei before assignment'),
            ('empty','Empty after refinement'),('unresolved','Unmatched projected nuclei after refinement')]
    for ax,(column,title) in zip(axes.flat,panels):
        for offset,mode,color in [(-.2,'corrected','#186c83'),(.2,'raw','#c67730')]:
            values=summary.loc[summary.projection==mode].set_index('organoid').loc[names,column]
            bars=ax.bar(x+offset,values,width=.36,label=mode.title(),color=color)
            ax.bar_label(bars,padding=2,fontsize=9)
        ax.set_xticks(x,[n.replace('day4p5_','') for n in names])
        ax.set_title(title,fontsize=11)
        ax.spines[['top','right']].set_visible(False)
        ax.margins(y=.2)
    axes[0,0].legend(frameon=False,fontsize=9,loc='upper left')
    fig.supxlabel('Final unmatched counts exclude ignored deep extras and rejected projections.',fontsize=9)
    return fig


def plot_assignment_summary(records):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    names=list(records);x=np.arange(len(names));bottom=np.zeros(len(names))
    for label,color in [('Locked safe','#22c78c'),('Other assigned','#519bff'),('Unassigned','#ff365d')]:
        values=[]
        for r in records.values():
            n=r['assignment']['nuclei']
            values.append(int(n.locked.sum()) if label=='Locked safe' else int(((n.assigned_patch>=0)&~n.locked).sum()) if label=='Other assigned' else int((n.assigned_patch<0).sum()))
        axes[0].bar(x,values,bottom=bottom,label=label,color=color);bottom+=values
    for offset,label,color in [(-.2,'Empty patches','#ffb52e'),(.2,'Unresolved excess','#ff365d')]:
        values=[int((r['assignment']['patches'].assigned_count==0).sum()) if label=='Empty patches' else
                int((r['assignment']['patches'].unassigned_inside>0).sum()) for r in records.values()]
        axes[1].bar(x+offset,values,width=.38,label=label,color=color)
    for ax,title in zip(axes,['Final nucleus assignments','Patches needing inspection']):
        ax.set_xticks(x,[n.replace('day4p5_','') for n in names]);ax.set_title(title);ax.legend(fontsize=8);ax.set_ylabel('Count')
    return fig
