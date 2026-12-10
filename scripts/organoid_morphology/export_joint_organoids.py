#!/usr/bin/env python3
"""Consolidate audited organoid coefficients, openings and cell conditions."""
import argparse
from pathlib import Path
from organograph.organoid_morphology.export import export_joint_dataset
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path);parser.add_argument('--export',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();print(export_joint_dataset(**vars(args)).groupby('split').size())
