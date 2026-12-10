"""Export small held-out opening perturbations without changing biological inputs."""
import argparse
from organograph.organoid_morphology.variants import export_joint_variants

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    export_joint_variants(workers=args.workers)
