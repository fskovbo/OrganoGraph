"""Serial, timed baseline-cohort study of the expanded geometry descriptors."""
from pathlib import Path
from dataclasses import asdict,replace
from time import perf_counter
import hashlib,json,platform,os
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .dataset_paths import default_cap_dataset,file_sha256
from .radial_representation import load_radial_representation
from .shape_descriptors import DESCRIPTORS,DescriptorConfig,RadialShapeMeasurements,mesh_shape_descriptors


def _json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())+'\n')


def covariance_tables(frame,output):
    """Common complete cases for comparable covariance/correlations; no imputation."""
    output=Path(output);columns=list(DESCRIPTORS);values=frame[columns].replace([np.inf,-np.inf],np.nan)
    complete=values.notna().all(1);common=values.loc[complete]
    if len(common)<2:raise ValueError('Insufficient complete crypts for a joint covariance matrix')
    common.cov(ddof=1).to_csv(output/'covariance.csv')
    common.corr().to_csv(output/'pearson.csv');common.corr(method='spearman').to_csv(output/'spearman.csv')
    # Preserve all available values as supplemental tables; pairwise covariance
    # need not be positive semidefinite when availability differs between pairs.
    values.cov().to_csv(output/'covariance_pairwise.csv')
    valid=values.notna().to_numpy(dtype=np.int64)
    pd.DataFrame(valid.T@valid,index=columns,columns=columns).to_csv(output/'pairwise_counts.csv')
    availability=pd.DataFrame(dict(quantity=columns,n_available=values.notna().sum().to_numpy(),
        n_missing=values.isna().sum().to_numpy(),mean=values.mean().to_numpy(),std=values.std().to_numpy()))
    availability.to_csv(output/'availability.csv',index=False)
    frame.loc[complete,['sample_id','organoid_id','dataset','day']].to_csv(output/'covariance_cohort.csv',index=False)
    # Dataset-specific correlations make pooled batch/development associations visible.
    for dataset,group in frame.loc[complete].groupby('dataset'):
        group[columns].corr(method='spearman').to_csv(output/f'spearman_{dataset}.csv')
    corr=common.corr(method='spearman');pairs=[]
    for i,a in enumerate(columns):
        for b in columns[i+1:]:pairs.append(dict(first=a,second=b,spearman=float(corr.loc[a,b]),absolute_spearman=abs(float(corr.loc[a,b]))))
    pd.DataFrame(pairs).sort_values('absolute_spearman',ascending=False).to_csv(output/'correlated_pairs.csv',index=False)
    return complete


def synthetic_examples(config):
    from .basis import CapBasis
    q,f=CapBasis.build(4).reference_mesh(32,128);b=np.arange(len(q)-128,len(q));examples={}
    for name,angle in [('Shallow bulge',np.pi/3),('Hemisphere',np.pi/2),('Necked bud',2*np.pi/3)]:
        t=q[:,0]*angle/(np.pi/2);p=q[:,1]
        examples[name]=np.column_stack([np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)])
    base=examples['Hemisphere'];examples['Elliptical opening']=base*np.array([1,.5,1])
    examples['Straight lean']=base.copy();examples['Straight lean'][:,0]+=.4*base[:,2]
    examples['Bent']=base.copy();examples['Bent'][:,0]+=.5*base[:,2]**2
    examples['Nonplanar rim']=base.copy();examples['Nonplanar rim'][:,2]+=.1*np.sin(q[:,0])**6*np.cos(2*q[:,1])
    examples['Corrugated']=base*(1+.08*np.sin(q[:,0])**4*np.sin(2*q[:,0])**2*np.cos(8*q[:,1]))[:,None]
    records=[];profiles=[]
    for name,v in examples.items():
        h=np.ones(len(v)) if name in ['Shallow bulge','Hemisphere','Necked bud'] else None
        m,a,p=mesh_shape_descriptors(v,f,b,config=config,mean_curvature=h)
        records.append(dict(shape=name,**m,profile_success_fraction=a.get('profile_success_fraction',0)))
        profiles.extend(dict(shape=name,**r) for r in p)
    return pd.DataFrame(records),pd.DataFrame(profiles),examples,f,b


def run_study(output,dataset=None,*,config=None,limit=None,refinement_cases=12):
    import torch
    from . import shape_descriptors,morphometrics,radial_curvature
    dataset=default_cap_dataset()/'radial_v1' if dataset is None else Path(dataset)
    dataset=dataset.resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    config=DescriptorConfig() if config is None else config
    manifest=pd.read_csv(dataset/'manifest.csv',dtype={'dataset':str})
    cohort=manifest[manifest.variant.eq('baseline')].sort_values('sample_id').copy()
    cohort=cohort[cohort.dataset.isin(['20250929','20251201']) & cohort.day.ge(3.5)]
    selected=cohort[cohort.training_eligible.eq(True)&cohort.status.eq('ok')].copy()
    if selected.family_id.duplicated().any():raise ValueError('Duplicate baseline families')
    if limit is not None:selected=selected.iloc[np.unique(np.linspace(0,len(selected)-1,min(limit,len(selected))).astype(int))]
    if selected.empty:raise ValueError('No accepted baseline representations')
    cohort['included_in_study']=cohort.sample_id.isin(selected.sample_id)
    cohort.to_csv(output/'source_cohort.csv',index=False)
    files=[Path(__file__),Path(shape_descriptors.__file__),Path(morphometrics.__file__),Path(radial_curvature.__file__)]
    metadata=dict(dataset=str(dataset),manifest_sha256=file_sha256(dataset/'manifest.csv'),config=asdict(config),limit=limit,
        population='All accepted repaired baseline radial fits in 20250929/20251201, day >=3.5; no cell-condition eligibility filter',
        s='0=deepest projected membrane point, 1=fitted opening plane; opening-normal depth, not angular cap position or centerline arc length',
        virtual_closure='Same fan/ear closure as compact volume; profile contour fractions on closure are recorded',
        profile_orientation='Opening-parallel planes' if not config.refine_sections else 'One centroid-tangent update; normals blend back to opening normal for s=0.5..0.9',
        roughness='Intrinsic two-pass high-pass (I-S)^2 at ell=0.2 RMS, with geodesic rim taper 0.6 RMS; can still reflect broad shape; not pure wrinkle amplitude',
        curvature='Analytic radial H except angular pole, filled from first-ring mean for filtering and excluded from integration',
        timings='Serial wall-clock latency per crypt, one CPU BLAS/Torch thread; setup and warm-up excluded; I/O separate; no forward/backward training',
        code_sha256={str(p):file_sha256(p) for p in files},cpu=platform.processor(),platform=platform.platform(),
        numpy=np.__version__,torch=torch.__version__,cpu_count=os.cpu_count(),threads=1,refinement_cases=refinement_cases)
    cpu_file=Path('/proc/cpuinfo')
    if cpu_file.exists():metadata['cpu']=next((s.split(':',1)[1].strip() for s in cpu_file.read_text().splitlines() if s.startswith('model name')),metadata['cpu'])
    if (output/'settings.json').exists() and json.loads((output/'settings.json').read_text())!=metadata:raise ValueError('Study settings/code changed; choose a new output')
    if (output/'complete.json').exists():return json.loads((output/'complete.json').read_text())
    _json(output/'settings.json',metadata)
    pd.DataFrame([dict(quantity=k,**v) for k,v in DESCRIPTORS.items()]).to_csv(output/'definitions.csv',index=False)
    torch.set_num_threads(1);started=perf_counter();records=[];timings=[];profiles=[];audits=[];sources=[]
    with threadpool_limits(limits=1):
        tick=perf_counter();operator=RadialShapeMeasurements(config=config);setup_seconds=perf_counter()-tick
        operator.measure(load_radial_representation(dataset/selected.iloc[0].path))  # explicit warm-up
        for i,r in enumerate(selected.itertuples()):
            entry={key:getattr(r,key) for key in ['sample_id','family_id','organoid_id','dataset','day','timepoint','path']}
            start=perf_counter();source=dataset/r.path;sources.append(dict(sample_id=r.sample_id,path=str(source),sha256=file_sha256(source)))
            tick=perf_counter();rep=load_radial_representation(source);load_ms=(perf_counter()-tick)*1000
            try:
                values,audit,profile=operator.measure(rep);timing=audit.pop('timing_ms')
                status='ok' if np.isfinite(list(values.values())).all() else 'partial'
                records.append(dict(**entry,status=status,**values));audits.append(dict(sample_id=r.sample_id,**audit))
                profiles.extend(dict(sample_id=r.sample_id,**p) for p in profile)
                timings.append(dict(sample_id=r.sample_id,status=status,load_ms=load_ms,**timing,end_to_end_ms=(perf_counter()-start)*1000))
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                records.append(dict(**entry,status='failed',error=str(exc),**{k:np.nan for k in DESCRIPTORS}));audits.append(dict(sample_id=r.sample_id,error=str(exc)))
                timings.append(dict(sample_id=r.sample_id,status='failed',load_ms=load_ms,end_to_end_ms=(perf_counter()-start)*1000))
            if (i+1)%100==0 or i+1==len(selected):
                _json(output/'status.json',dict(state='measuring',completed=i+1,total=len(selected)))
                print(f'{i+1}/{len(selected)} measured; elapsed {perf_counter()-started:.1f}s',flush=True)
        frame=pd.DataFrame(records);frame.to_csv(output/'measurements.csv',index=False)
        pd.DataFrame(profiles).to_csv(output/'profiles.csv',index=False);pd.DataFrame(sources).to_csv(output/'source_fingerprints.csv',index=False)
        pd.DataFrame(audits).to_csv(output/'audit.csv',index=False)
        time=pd.DataFrame(timings);time.to_csv(output/'timings.csv',index=False)
        names=[k for k in time if k.endswith('_ms')]
        timing_summary=pd.DataFrame([dict(stage=k,n_measured=int(time[k].notna().sum()),mean_ms=time[k].mean(),median_ms=time[k].median(),p95_ms=time[k].quantile(.95)) for k in names])
        timing_summary.to_csv(output/'timing_summary.csv',index=False)
        complete=covariance_tables(frame,output)
        # Deterministic, evenly spaced cohort sample; no selecting by errors.
        refinement=[]
        if refinement_cases:
            finer=RadialShapeMeasurements(config=replace(config,rings=2*config.rings,sectors=2*config.sectors))
            for j in np.unique(np.linspace(0,len(selected)-1,min(refinement_cases,len(selected))).astype(int)):
                r=selected.iloc[j];values,audit,_=finer.measure(load_radial_representation(dataset/r.path))
                for key in DESCRIPTORS:refinement.append(dict(sample_id=r.sample_id,quantity=key,coarse=frame.iloc[j][key],fine=values[key]))
            pd.DataFrame(refinement).to_csv(output/'refinement.csv',index=False)
        synthetic,synthetic_profiles,examples,faces,rim=synthetic_examples(config)
        synthetic.to_csv(output/'synthetic.csv',index=False);synthetic_profiles.to_csv(output/'synthetic_profiles.csv',index=False)
        np.savez_compressed(output/'synthetic_meshes.npz',names=np.array(list(examples)),vertices=np.stack(list(examples.values())),faces=faces,boundary=rim)
    summary=dict(n_source_baselines=len(cohort),source_status_counts=cohort.status.value_counts().to_dict(),n_attempted=len(selected),
        measurement_status_counts=frame.status.value_counts().to_dict(),n_complete_for_covariance=int(complete.sum()),
        n_organoids=int(frame.organoid_id.nunique()),n_descriptors=len(DESCRIPTORS),operator_setup_seconds=setup_seconds,
        study_elapsed_seconds=perf_counter()-started,mean_compute_ms=float(time.total_compute_ms.mean()),
        median_compute_ms=float(time.total_compute_ms.median()),p95_compute_ms=float(time.total_compute_ms.quantile(.95)),
        mean_load_ms=float(time.load_ms.mean()),mean_end_to_end_ms=float(time.end_to_end_ms.mean()),
        refined_case_count=len(refinement)//len(DESCRIPTORS),state='complete')
    _json(output/'complete.json',summary);_json(output/'status.json',summary);return summary
