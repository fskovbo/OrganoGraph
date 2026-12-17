"""Notebook 31. Evaluate residual conflicts in an explicit notebook 30 coordinate frame."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

import run_bcat_local_review as source
from organograph.segmentation import (local_reconstruction as local, tissue_walls as walls,
                                     tissue_refinement as joint)

OUT = source.OUT.parent/'bcat_tissue_review'
NAMES = source.NAMES


def measure(name, rec):
    tag = source.previous.lat.key(str(rec['basal']['folder']),walls)
    folder = OUT/name/tag
    folder.mkdir(exist_ok=True,parents=True)
    cache = folder/'paths.npz'
    files = [folder/(k+'.csv') for k in ('walls','matching','areas')]
    if not cache.exists():
        review = local.Review(rec)
        evidence,pairs,areas,paths = walls.measure(review,rec,*source.previous.inputs(name))
        for table,file in zip((evidence,pairs,areas),files):
            table.to_csv(file,index=False)
        np.savez_compressed(folder/'building.npz',**paths)
        (folder/'building.npz').replace(cache)
    with np.load(cache) as z:
        return (*[pd.read_csv(f) for f in files],dict(z),folder)


def one(name,mode='off',offset=None,*,checks=0,basal_info=None,apical_source=None):
    decision = source.register(name,mode,offset)
    stages,_,origin = source.one(name,decision,basal_info=basal_info,apical_source=apical_source)
    before,rec = stages[0],stages[-1]
    h,m,a,paths,d = measure(name,rec)
    profile = dict(registration=decision.metadata(),original=str(origin),evidence=str(d),
                   tests=walls.TESTS,extra_nuclei=False,deletions=False)
    folder = d/('review_'+source.previous.lat.key(profile,joint,local))
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'settings.json').write_text(json.dumps(profile,indent=2))
    if not (folder/'network.npz').exists():
        print(name,'Evaluating local neighborhoods',flush=True)
        q = local.Review(rec)
        decisions,alternatives = joint.reconstruct(q,h,m,a,paths)
        vacancies = joint.vacancies(q,paths)
        print(name,'Checking containment and repeating previous splits',flush=True)
        data = q.result()
        replay = joint.replay(before,rec,h,paths)
        for key,table in [('decisions',decisions),('alternatives',alternatives),
                          ('vacancies',vacancies),('replay',replay)]:
            if len(table.columns):
                data[key] = table
        source.previous.two.save(folder,data,source.previous.two.ARRAYS)
    final = source._stage(rec,folder)
    final['stage'] = 'Joint review'
    b = final['basal']
    for k in ('alternatives','decisions','replay'):
        b.setdefault(k,pd.DataFrame())
    if checks:
        check = d/('masked_'+source.previous.lat.key([checks],joint,source.validation)+'.csv')
        if not check.exists():
            print(name,'Checking hidden edges',flush=True)
            test = joint.challenge(local.Review(rec),rec,h,m,paths,checks)
            if not len(test):
                raise ValueError('No eligible edge controls for '+name)
            test.to_csv(check,index=False)
        b['masked'] = pd.read_csv(check)
    return dict(prelocal=before,start=rec,final=final,walls=h,matching=m,areas=a,paths=paths,folder=folder)


def tables(data):
    b = data['final']['basal']
    return dict(walls=data['walls'],matching=data['matching'],areas=data['areas'],
                pairs=data['final']['apical']['pairs'],
                **{k:b[k] for k in ('decisions','alternatives','vacancies','replay',
                                    'nuclei','patches','masked') if k in b})


def run(mode='off',*,offsets=None,names=NAMES,checks=0):
    """Automatic shifts estimated independently. Off, auto and per-sample manual are exclusive."""
    if mode=='manual' and (not offsets or set(offsets)!=set(names)):
        raise ValueError('Supply a separate manual offset for each sample')
    if mode!='manual' and offsets is not None:
        raise ValueError('Only manual mode accepts offsets')
    if checks<0 or not names:
        raise ValueError('Check sample names and control count')
    results = {name:one(name,mode,offsets[name] if offsets else None,checks=checks) for name in names}
    manifest = dict(mode=mode,checks=checks,folders={name:str(r['folder']) for name,r in results.items()})
    out = OUT/('study_'+source.previous.lat.repaired._digest(manifest))
    out.mkdir(exist_ok=True,parents=True)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    combined,summary = {},[]
    for name,r in results.items():
        for stage in ('start','final'):
            x = r[stage]
            summary.append(dict(stage=stage,mode=mode,transform=x['registration'].label,
                                **source.previous.metrics(name,x)))
        for key,tab in tables(r).items():
            if len(tab):
                combined.setdefault(key,[]).append(tab.assign(organoid=name))
    combined = {k:pd.concat(rows,ignore_index=True) for k,rows in combined.items()}
    combined['summary'] = pd.DataFrame(summary)
    for k,df in combined.items():
        df.to_csv(out/(k+'.csv'),index=False)
    return results,combined,out


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('off','auto'),default='off')
    parser.add_argument('--organoid',choices=NAMES)
    parser.add_argument('--checks',type=int,default=0,help='Number of masked edges per organoid')
    args = parser.parse_args()
    _,tables_out,out = run(args.mode,names=[args.organoid] if args.organoid else NAMES,checks=args.checks)
    print(tables_out['summary'].to_string(index=False),out,sep='\n')

