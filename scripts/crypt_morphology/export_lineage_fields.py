#!/usr/bin/env python3
"""Export native radial-chart cell-lineage probability fields beside the cap data."""
import argparse
from organograph.crypt_morphology.dataset_paths import default_cap_dataset
from organograph.crypt_morphology.lineage_fields import export_lineage_fields
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=__import__('pathlib').Path,default=default_cap_dataset()/'radial_v1')
    p.add_argument('--output',type=__import__('pathlib').Path)
    p.add_argument('--limit',type=int)
    a=p.parse_args();export_lineage_fields(a.dataset,a.output or a.dataset.parent/'lineage_fields_v1',limit=a.limit)
