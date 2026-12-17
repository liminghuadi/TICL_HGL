"""Rebuild the frozen scorer cache from released ICL probabilities (Eqs. 3-7)."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from Lmodels import PriorScorer
from utils import ROOT,CONFIGS
from evaluate import normalize


def prepare_prior(dataset,seed,output,data_root=None):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    folder=Path(data_root or ROOT/'dataset')/dataset
    z=np.load(folder/'icl_probabilities.npz')
    train=torch.tensor(normalize(z['train']),dtype=torch.float32)
    test=torch.tensor(normalize(z['test']),dtype=torch.float32)
    y=torch.tensor(np.loadtxt(folder/'labels_tr.csv',delimiter=',').astype(np.int64))
    if train.ndim!=3 or train.shape[1]!=3 or len(train)!=len(y):raise ValueError('Invalid ICL cache')
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+8001)
        model=PriorScorer(train.shape[-1]);recipe=CONFIGS[dataset]['recipe']
        optimizer=torch.optim.Adam(model.parameters(),lr=recipe['lr'],weight_decay=recipe['weight_decay'])
        for _ in range(1201):
            optimizer.zero_grad();weights=model(train)
            loss=F.nll_loss((weights[:,:,None]*train).sum(1).clamp_min(1e-12).log(),y)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite scorer loss')
            loss.backward();optimizer.step()
        model.eval().requires_grad_(False)
        with torch.no_grad():rtrain=model(train).numpy();rtest=model(test).numpy()
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('wb') as f:
        np.savez_compressed(f,train_prob=train.numpy(),test_prob=test.numpy(),train_prior=rtrain,test_prior=rtest)
    return dict(dataset=dataset,seed=seed,updates=1201,loss=float(loss.detach()),output=str(output))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=list(CONFIGS),required=True)
    p.add_argument('--seed',type=int,choices=[11,22,33,44,55],default=11)
    p.add_argument('--data-root',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare_prior(a.dataset,a.seed,a.output,a.data_root)))
