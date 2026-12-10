#!/usr/bin/env python3
"""Export baseline cell graphs and lineage fields with cell-identity boundaries."""
from pathlib import Path
import argparse
from organograph.crypt_morphology.cell_spatial import export_cell_spatial
from organograph.crypt_morphology.dataset_paths import default_cap_dataset

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    cap=default_cap_dataset(Path(__file__).resolve().parents[3]/'NicoleData')
    p.add_argument('--radial-dataset',type=Path,default=cap/'radial_v1')
    p.add_argument('--output',type=Path,default=cap/'cell_spatial_v1')
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    print(export_cell_spatial(args.radial_dataset,args.output,workers=args.workers))
