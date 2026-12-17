"""Run the standalone TICL-HGL model."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
import argparse
from train_test import train_test, MODES
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',choices=['ROSMAP','BRCA','LGG','GBM'],default='ROSMAP')
    parser.add_argument('--seed',choices=[11,22,33,44,55],type=int,default=11)
    parser.add_argument('--mode',choices=MODES,default='full')
    parser.add_argument('--device',default='auto',help='auto, cpu, cuda, or cuda:N')
    parser.add_argument('--updates',type=int,default=1201)
    parser.add_argument('--pretrain-updates',type=int,default=500)
    parser.add_argument('--data-root',default=None,help='Directory containing ROSMAP/BRCA/LGG/GBM')
    parser.add_argument('--output-root',default=None)
    args=parser.parse_args()
    train_test(args.dataset,args.seed,args.mode,args.updates,args.device,
               args.pretrain_updates,args.data_root,args.output_root)
