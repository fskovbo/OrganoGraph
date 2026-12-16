"""Inspect local edits on a shared Bcat surface and spatial registration checks."""
import numpy as np

from . import two_surfaces as view


def spatial_checks(decisions):
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,len(decisions),figsize=(4*len(decisions),3.7),
                            layout='constrained',squeeze=False)
    for ax,(name,d) in zip(axes[0],decisions.items()):
        ax.axhline(0,color='#cccccc',lw=.8)
        ax.axvline(0,color='#cccccc',lw=.8)
        for f in d.folds:
            x,y = np.array([f['trained'],f['local']])[:,:2].T
            ax.plot(x,y,color='#8792a0',lw=1,alpha=.6)
            ax.scatter(x[1],y[1],s=f['size']*.55,alpha=.45,color='#158384' if f['gain']>0 else '#b62f48')
        delta = d.registration.offset_xyz_um or (0,0,0)
        ax.scatter(*delta[:2],s=90,marker='x',lw=2.5,color='#112553')
        ax.set(title=f"{name.split('day4p5_')[-1]} · {delta[0]:g}, {delta[1]:g}, {delta[2]:g} µm",
               xlabel='X shift (µm)',ylabel='Y shift (µm)',aspect='equal',xlim=(-5,5),ylim=(-5,5))
    fig.suptitle('Independent local optima and applied translations')
    return fig


def patch_comparison(stages,name,patch):
    first,last = list(stages.values())[0][name],list(stages.values())[-1][name]
    record = dict(last,basal_before=first['basal'])
    return view.comparison(record,'basal',patch,patch=True)


def _zoom(fig,rec,patch):
    if patch is None:
        view._pair_camera(fig,rec,None)
        return
    e = rec['edges']
    ids = e.loc[(e.cell_a==patch)|(e.cell_b==patch),'edge_id']
    mask = np.isin(rec['segment_edge'],ids)
    points = rec['segments'][mask].reshape(-1,3)
    v = rec['sample_xyz'][rec['sample_faces'][rec['segment_faces'][mask]]]
    normal = np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]).sum(0)
    eye = 1.65*view.cell_layers.unit(normal)
    up = np.eye(3)[np.argmin(abs(eye))]
    mid = points.mean(axis=0)
    r = max(14.,1.7*np.linalg.norm(points-mid,axis=1).max())
    scene = fig.layout.scene
    for axis,x in zip((scene.xaxis,scene.yaxis,scene.zaxis),mid):
        axis.update(autorange=False,range=[x-r,x+r])
    scene.camera = dict(eye=dict(zip('xyz',eye)),up=dict(zip('xyz',up)),center=dict(x=0,y=0,z=0))


def viewer(results,initial,mode='off'):
    """One Plotly scene. Keep camera and case fixed while comparing fitting stages."""
    import ipywidgets as w
    from IPython.display import display
    import matplotlib.pyplot as plt
    stages = list(results[mode])
    frame = w.Dropdown(options=list(results),value=mode,description='Registration',
                       style={'description_width':'initial'},layout={'width':'230px'})
    stage = w.ToggleButtons(options=stages,value=stages[-1])
    panel,ctrl = view.basal_pairs_widget(results[mode][stage.value],initial=initial)
    name,fig = ctrl['name'],ctrl['figure']
    case = w.Dropdown(layout={'width':'460px'})
    notice, text, detail = w.HTML(),w.HTML(),w.Output()
    state = {}

    def select(event=None):
        if state.get('busy'):
            return
        before = results[frame.value][stages[0]][name.value]['basal']
        ctrl['focus'].index = 0
        with fig.batch_update():
            _zoom(fig,before,case.value)
        detail.clear_output(wait=True)
        text.value = ''
        if case.value is None:
            detail.clear_output()
            return
        row = state['rows'][case.value]
        text.value = (f'<b>Patch {case.value}</b> · {row.reason} · local area ratio {row.area_ratio:.2f}'
                      f' · {row.alternatives} alternatives'
                      + (f' · gain {row.gain:.2f}' if np.isfinite(row.gain) else ''))
        if np.isfinite(getattr(row,'peak_coverage',np.nan)):
            text.value += f'<br>Best basal ridge · {row.peak_coverage:.0%} coverage'
            if np.isfinite(row.wall_coverage):
                text.value += f' · fitted divider · {row.wall_coverage:.0%} coverage'
                if row.wall_coverage < .4:
                    text.value += ' · <b>Weak basal evidence · review this divider</b>'
        with detail:
            plot = patch_comparison(results[frame.value],name.value,case.value)
            display(plot)
            plt.close(plot)

    def options():
        last = results[frame.value][stages[-1]][name.value]['basal']
        choices = [('Whole organoid',None)]
        rows = {}
        for key in ('edits','vacancies'):
            for r in last[key].itertuples():
                rows[r.parent] = r
                if key=='edits':
                    label = f'Divider → {r.child}' if r.accepted else 'Crowded'
                else:
                    label = r.method
                old = results[frame.value][stages[0]][name.value]['basal']['nuclei']
                located = old.loc[old.containing_patch.eq(r.parent),'cell_id']
                suffix = ' / '.join(i.split('_')[-1] for i in located)
                choices.append((f'{label} · {r.parent} · {suffix or r.reason}',r.parent))
        state.update(busy=True,rows=rows)
        case.options = choices[:1]+sorted(choices[1:],key=lambda x:not rows[x[1]].accepted)
        case.index = 0
        state['busy'] = False
        select()

    def change(event=None):
        records = results[frame.value][stage.value]
        if event is not None and event['owner'] is not name:
            ctrl['refresh'](records)
        rec = records[name.value]
        reg = rec['registration']
        color = '#b9431a' if reg.enabled else '#126457'
        notice.value = (f'<b style="color:{color}">{reg.label}</b> · {rec["calibration"].reason}'
                        ' · Deep tracking ON · 3D review ON')
        fig.update_layout(title=dict(text=f'{stage.value} · {reg.label}',x=.02,
                                     font=dict(size=14,color=color)),margin_t=42)
        if event is None or event['owner'] is not stage:
            options()

    def pair(event):
        if event['new'] is not None and case.value is not None:
            state['busy'] = True
            case.index = 0
            state['busy'] = False
            text.value = ''
            detail.clear_output()

    case.observe(select,names='value')
    ctrl['focus'].observe(pair,names='value')
    for w0 in (stage,frame,name):
        w0.observe(change,names='value')
    change()
    ctrl.update(case=case,stage=stage,mode=frame,notice=notice)
    return w.VBox([notice,w.HBox([frame,stage],layout={'flex_flow':'row wrap'}),
                   case,text,panel,detail]),ctrl

