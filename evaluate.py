"""Metrics and saved-trajectory analyses for manuscript Tables V/VI and Figs. 4/5."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def normalize(p):
    p=np.asarray(p,np.float64)
    if not np.isfinite(p).all() or np.any(p<0) or np.any(p.sum(-1)<=0):
        raise ValueError('Probabilities must be finite, nonnegative, and have positive row sums')
    p=np.maximum(p,1e-12)
    return p/p.sum(-1,keepdims=True)


def classification_metrics(y,p):
    p=np.asarray(p); y=np.asarray(y,dtype=np.int64); labels=p.argmax(-1)
    if p.ndim!=2 or len(p)!=len(y) or not np.isfinite(p).all():
        raise ValueError('Invalid prediction shape or nonfinite scores')
    k=p.shape[1]
    if not np.array_equal(np.unique(y),np.arange(k)):
        raise ValueError('AUC requires every class in the evaluation labels')
    auc=roc_auc_score(y,p[:,1]) if k==2 else np.mean([roc_auc_score(y==c,p[:,c]) for c in range(k)])
    return dict(ACC=100*accuracy_score(y,labels),
                MacroF1=100*f1_score(y,labels,average='macro'),
                WeightedF1=100*f1_score(y,labels,average='weighted'),AUC=100*auc)


def select_update(y,p):
    # Match the released ACC -> Macro-F1 -> Weighted-F1 -> earliest rule.
    values=[(accuracy_score(y,v.argmax(1)),f1_score(y,v.argmax(1),average='macro'),
             f1_score(y,v.argmax(1),average='weighted')) for v in p]
    return max(range(len(values)),key=lambda i:(*[round(v,12) for v in values[i]],-i))


def analyze(run_dir,data_dir,weights=None):
    run_dir=Path(run_dir);data_dir=Path(data_dir)
    graph=np.load(run_dir/'probabilities.npy',mmap_mode='r')[:,0]
    icl=normalize(np.load(data_dir/'icl_probabilities.npz')['test']).mean(1)
    y=np.loadtxt(data_dir/'labels_te.csv',delimiter=',').astype(np.int64)
    mix=lambda w:((1-w)*icl+w*normalize(graph)).astype(np.float32)
    fixed=select_update(y,mix(0.5));rows=[]
    for weight in [i/20 for i in range(21)] if weights is None else weights:
        if not 0<=weight<=1:raise ValueError('graph weight must be in [0,1]')
        pred=mix(weight);selected=select_update(y,pred)
        for protocol,index in [('weight_specific_TEST_best',selected),('fixed_update_at_half',fixed)]:
            rows.append(dict(graph_weight=float(weight),protocol=protocol,selected_update=index+1,
                             **classification_metrics(y,pred[index])))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    rows=analyze(args.run_dir,args.data_dir)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(f'Saved {len(rows)} sensitivity results to {args.output}')
