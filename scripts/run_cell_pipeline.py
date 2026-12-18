"""Replay the selected 3D reconstruction and its uncertainty controls from notebook 40."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from time import perf_counter


def run(name,*,resume=False,from_final=False):
    import run_cell_apical as ap
    import run_cell_shape as chart
    import run_cell_assignment as assignment
    import export_cell_reconstruction as cells
    if name not in ap.NAMES:
        raise ValueError(f'No notebook 40 checkpoint for {name}')
    root = ap.OUT/name
    if from_final and not (root/'final/settings.json').is_file():
        raise FileNotFoundError(f'Missing finalized assignment in {root}')
    record = root/'timings.json'
    if root.exists() and not resume and (not from_final or record.exists() or (root/'reconstruction').exists()):
        raise FileExistsError(f'Choose a new output directory to preserve {root}')
    root.mkdir(parents=True,exist_ok=True)
    timings = json.loads(record.read_text()) if resume and record.exists() else {}
    start = perf_counter()
    def checkpoint(stage):
        nonlocal start
        t = perf_counter()
        timings[stage] = t-start
        start = t
        temp = record.with_suffix('.tmp')
        temp.write_text(json.dumps(timings,indent=2))
        temp.replace(record)
        print(name,stage,round(timings[stage],2),'seconds',flush=True)

    print(name,'registration ON',ap.io.read(ap.io.OUT/name/'selection_auto.json')
          ['registration']['transform']['offset_xyz_um'],'µm')
    if not from_final and 'independent' not in timings:
        ap.trial(name,'flexible')
        checkpoint('independent')
    if not from_final and 'guidance' not in timings:
        chart.calibrate(name,compare=True)
        checkpoint('guidance')
    if not from_final and 'assignment' not in timings:
        # Pre-edit assignments suffice for the nine-way stability diagnostic.
        assignment.review(name,assignment.POLICIES,edit_only='balanced')
        assignment.finalize(name)
        checkpoint('assignment')
    if 'first_map' not in timings and 'registration' not in timings:
        chart.align(name,{'strong_fit':chart.ELASTIC},calibration='strong',steps=(6,12))
        checkpoint('first_map')
    if 'registration' not in timings:
        chart.align(name,{'linked':replace(chart.LINK,paired=1.)},calibration='strong_fit12',
                    resolution=2,steps=(10,))
        checkpoint('registration')
    if 'pressure_controls' not in timings and 'sensitivity' not in timings:
        # Controls sample weak guidance, pressure, physical density, resolution,
        # shape regularization and the removal of side correspondences.
        chart.align(name,{'pressure':chart.VARIANTS['pressure']},steps=(7,),guides=True)
        chart.align(name,{'softmix':chart.FINE['local']},calibration='soft',steps=(12,))
        chart.align(name,{'local':chart.FINE['local']},resolution=2,steps=(10,))
        chart.calibrate_physical(name,{'density':chart.PHYSICAL['density']})
        chart.align(name,{'density_fit':chart.ELASTIC},calibration='density',steps=(12,))
        checkpoint('pressure_controls')
    if 'selective' not in timings and 'sensitivity' not in timings:
        chart.align(name,{'select':chart.SELECT},calibration='strong',resolution=2,steps=(14,))
        checkpoint('selective')
    if 'alternative_maps' not in timings and 'sensitivity' not in timings:
        chart.align(name,{'resume':chart.LINK},calibration='strong_fit12',resolution=2,steps=(10,))
        checkpoint('alternative_maps')
    if 'sensitivity' not in timings:
        cells.sensitivity(name)
        checkpoint('sensitivity')
    if 'walls' not in timings:
        cells.Study(name,cells.SELECTED).compare()
        checkpoint('walls')
    if 'export' not in timings:
        cells.export(name,'local')
        checkpoint('export')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',nargs='+',help='Specimen names, e.g. day4p5_A06_25')
    parser.add_argument('--out',required=True,type=Path,help='Fresh output root for this replay')
    parser.add_argument('--resume',action='store_true',help='Continue the same replay at its first unfinished stage')
    parser.add_argument('--from-final',action='store_true',
                        help='Reuse saved apical fit, guidance and finalized assignments in a fresh replay directory')
    args = parser.parse_args()
    os.environ['ORGANOGRAPH_CELL_OUTPUT'] = str(args.out.resolve())
    for specimen in args.name:
        run(specimen,resume=args.resume,from_final=args.from_final)
