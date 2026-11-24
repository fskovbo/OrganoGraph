#!/usr/bin/env python3
"""Report export fidelity, exclusions and source meshes for human review."""
from pathlib import Path
from organograph.crypt_morphology.dataset_paths import default_cap_dataset
import argparse,json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from organograph.plotting.radial_export import plot_radial_export_errors,plot_radial_export_sample,plot_radial_export_review_grid


def summarize(dataset, examples=8):
    dataset=Path(dataset);out=dataset/'report';out.mkdir(exist_ok=True)
    if not (dataset/'complete.json').exists():raise ValueError('Export is not complete')
    table=pd.read_csv(dataset/'manifest.csv');settings=json.loads((dataset/'settings.json').read_text())
    baseline=table[table.variant.eq('baseline')]
    statuses=table.groupby(['variant','status'],dropna=False).size().rename('cuts').reset_index()
    statuses.to_csv(out/'status_by_variant.csv',index=False)
    grouped=table.groupby(['dataset','day','variant','status'],dropna=False).size().rename('cuts').reset_index()
    grouped.to_csv(out/'status_by_dataset_day.csv',index=False)
    reasons=table[~table.status.eq('ok')].groupby(['status','error'],dropna=False).size().rename('cuts').reset_index()
    reasons.to_csv(out/'exclusion_reasons.csv',index=False)
    # Explicit candidates for visual review, never automatically called segmentation errors.
    candidates=table[table.status.isin(['fit_failed','quality_rejected'])].copy()
    candidates['is_baseline']=candidates.variant.eq('baseline')
    candidates=candidates.sort_values(['is_baseline','status','symmetric_surface_rms_relative','sample_id'],ascending=[False,True,False,True])
    candidates.to_csv(out/'review_candidates.csv',index=False)
    limits=settings['config']
    fig=plot_radial_export_errors(table,surface_limit=limits['max_surface_rms_relative'],rim_limit=limits['max_rim_rms_relative'])
    fig.savefig(out/'fit_errors.png',dpi=180,bbox_inches='tight');plt.close(fig)
    links=[]
    # Show both geometric-fit failures and inaccurate completed fits.
    failed=candidates[candidates.status.eq('fit_failed')].drop_duplicates('family_id').head(examples//2)
    rejected=candidates[candidates.status.eq('quality_rejected')].drop_duplicates('family_id').head(examples-len(failed))
    selected=pd.concat([failed,rejected]).drop_duplicates('sample_id')
    selected.to_csv(out/'illustrated_candidates.csv',index=False)
    for index,(_,row) in enumerate(selected.iterrows()):
        name=f'review_{index:02d}.html'
        plot_radial_export_sample(dataset,row).write_html(out/name,include_plotlyjs='directory')
        links.append(f"- [{row.sample_id}]({name}): {row.status}; {row.error}")
    if len(selected):
        previews=pd.concat([failed.head(2),rejected.head(2)])
        fig=plot_radial_export_review_grid(dataset,previews.to_dict('records'))
        fig.savefig(out/'review_previews.png',dpi=130,bbox_inches='tight');plt.close(fig)
    available=table[~table.status.eq('unavailable_source')]
    summary=dict(total_source_cuts=len(table),available_source_cuts=len(available),
        status_counts=table.status.value_counts().to_dict(),baseline_status_counts=baseline.status.value_counts().to_dict(),
        training_cuts=int(table.training_eligible.sum()),training_families=table[table.training_eligible].family_id.nunique(),
        blacklist=settings['blacklist'],sidecar_npz_bytes=sum(p.stat().st_size for p in (dataset/'samples').rglob('*.npz')))
    (out/'export_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    text=['# Lightweight radial export',f"Source: `{(dataset/settings['source_root']).resolve()}`.",
        f"{summary['training_cuts']} eligible cuts in {summary['training_families']} families; {len(table)} source attempts, {len(available)} available cuts.",
        'All status counts: `'+json.dumps(summary['status_counts'])+'`. Baselines: `'+json.dumps(summary['baseline_status_counts'])+'`.',
        'Each sidecar stores log-radius/opening coefficients, size/pose and source provenance. Raw meshes remain in the cap export; source paths are relative and checksummed. Scalar fields are refitted from raw source-vertex values when present.',
        'The origin uses the same opening-centred nearest-feasible rule for every cut. No learned or family-specific origin is substituted.',
        f"Fidelity thresholds, set before learning: surface RMS ≤ {100*limits['max_surface_rms_relative']:g}% and rim RMS ≤ {100*limits['max_rim_rms_relative']:g}% of source RMS radius, with no numerical geometry warning. Borderline/failing checks are refined. These are initial operational thresholds, not biological tolerances.",
        '![Fit errors](fit_errors.png)',
        'Training requires both an accepted baseline and accepted individual cut. All unavailable source cuts, fit failures and rejected fits remain in the manifest. An explicit family/sample blacklist with reasons is supported; it is empty for this run.',
        '## Review candidates','These cases were selected by export failure/fidelity, before learning. Difficulty fitting a radial field does not establish a segmentation error. Review both source and reconstruction; genuine unusual morphology can also be excluded by these thresholds.',
        '\n'.join(links),
        'See `review_candidates.csv`, `exclusion_reasons.csv`, `status_by_variant.csv` and `status_by_dataset_day.csv`. A future blacklist should include exact IDs and a human-readable reason; changing it requires a new versioned output directory.']
    (out/'radial_export_summary.md').write_text('\n\n'.join(text)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=default_cap_dataset()/'radial_v1')
    parser.add_argument('--examples',type=int,default=8)
    args=parser.parse_args();summarize(args.dataset,args.examples)
