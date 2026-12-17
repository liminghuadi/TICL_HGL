from __future__ import annotations
import math,random,sys,json,hashlib,time,copy
from pathlib import Path
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict,List,Tuple
import numpy as np
import torch
from torch import nn,Tensor
from torch.nn import functional as F
from torch.nn import init
from utils import *
from Lmodels import *
from evaluate import classification_metrics

MODES=('full','without_icl','without_scorer','without_graph',
       'without_fusion_evidence','without_shortcut','without_both',
       'no_input_guidance','shuffled_guidance')
def class_sample_weights(y, classes, mode='inverse'):
    counts = torch.bincount(y, minlength=classes).float()
    if torch.any(counts == 0):
        raise ValueError('A class is missing from fit labels.')
    if mode == 'inverse':
        w = len(y) / (classes * counts)
    elif mode == 'uniform':
        w = torch.ones_like(counts)
    elif mode == 'source_frequency':
        w = counts / len(y)
    else:
        raise ValueError('Unknown weighting mode.')
    return w[y]
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_optimizers(model, cfg, pretraining=False):
    lr = cfg['lr_pretrain'] if pretraining else cfg['lr_encoder']
    optim = []
    for m in range(3):
        p = list(model.encoders[m].parameters()) + list(model.aux[m].parameters())
        if not pretraining and len(model.projectors):
            p += list(model.projectors[m].parameters())
        optim.append(torch.optim.Adam(p, lr=lr, weight_decay=0.0))
    fusion = torch.optim.Adam(model.fusion.parameters(), lr=cfg['lr_fusion'], weight_decay=0.0)
    return (optim, fusion)

def grad_norm(params):
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    n = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.detach()) for g in grads]))
    if not torch.isfinite(n):
        raise FloatingPointError('Non-finite gradient; run aborted, not silently clipped or skipped')
    return float(n)

def _backward(loss):
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite loss')
    loss.backward()
def representation_step(model, graphs, y, opts, cfg, seed, epoch, pretraining=False):
    model.train()
    w = class_sample_weights(y, model.classes, 'source_frequency')
    has_contrast = model.spec['contrast'] and (not pretraining)
    assert not has_contrast
    ce_values, norms = [], []
    for m in range(3):
        opts[m].zero_grad(set_to_none=True)
        g = graphs[m]
        h = model.encoders[m](dgl_graph(g) if cfg['backend'] == 'dgl' else g)['sam']
        ce = (F.cross_entropy(model.aux[m](h), y, reduction='none') * w).mean()
        _backward(ce)
        norms.append(grad_norm(list(model.encoders[m].parameters()) + list(model.aux[m].parameters())))
        opts[m].step()
        ce_values.append(float(ce.detach()))
    return {'repr_loss': sum(ce_values), 'encoder_ce': sum(ce_values), 'intra': 0.0, 'inter': 0.0, 'pair_weight_std': 0.0, 'repr_rho_mean': 0.0, 'encoder_grad_norm': max(norms), 'contrast_ramp': 0.0}
class PointEncoder(nn.Module):

    def __init__(self, reference):
        super().__init__()
        self.line1 = copy.deepcopy(reference.line1)
        self.layers = nn.ModuleList([copy.deepcopy(layer.mods['insam']) for layer in [reference.HGCN_convolution.conv1, reference.HGCN_convolution.conv2, reference.HGCN_convolution.conv3]])
        self.dropout = reference.HGCN_convolution.dropout

    def forward(self, g):
        h = self.line1(g.sam)
        for layer in self.layers:
            h = F.dropout(F.leaky_relu(h @ layer.weight + layer.bias, 0.25), self.dropout, training=self.training)
        return {'sam': h}

def train_test(dataset='ROSMAP', seed=11, mode='full', updates=1201, device='auto',
               pretrain_updates=500, data_root=None, output_root=None):
    """The published full-TRAIN protocol, with unchanged random-number ordering."""
    import copy
    import os
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    activate_dense_source_backend()
    if updates < 1 or pretrain_updates < 0:
        raise ValueError('updates must be positive and pretrain_updates nonnegative')
    if mode not in MODES:
        raise ValueError(f'Unknown mode: {mode}')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device)
    rng_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    folder=Path(data_root or ROOT/'dataset')/dataset
    x=[np.loadtxt(folder/f'{i}_tr.csv',delimiter=',',dtype=np.float32) for i in (1,2,3)]
    q=[np.loadtxt(folder/f'{i}_te.csv',delimiter=',',dtype=np.float32) for i in (1,2,3)]
    y=np.loadtxt(folder/'labels_tr.csv',delimiter=',').astype(np.int64)
    cfg=deepcopy(CONFIGS[dataset]['cfg']);recipe=CONFIGS[dataset]['recipe'];amplitude,lr_scale=PROFILES[dataset]
    z=np.load(folder/'adjacency.npz');contexts=[SourceContext(v,z[f'adj{i}'],cfg['graph'],device) for i,v in enumerate(x,1)]
    graphs=[c.fit_graph(device) for c in contexts];set_seed(seed)
    model=SourceAlignedModel([v.shape[1] for v in x],len(y),len(np.unique(y)),cfg,'mohgcn_control',seed).to(device)
    if mode=='without_graph':model.encoders=nn.ModuleList([PointEncoder(e) for e in model.encoders])
    if mode!='without_icl':
        z=np.load(folder/f'prior_seed{seed}.npz')
        p=np.concatenate([z['train_prob'],z['test_prob']]);r=np.concatenate([z['train_prior'],z['test_prior']])
        if mode in ('without_scorer','without_both'):r=np.zeros_like(r)
        signal=np.stack([np.concatenate([p[:,i],r],-1) for i in range(3)],1)
        if mode=='shuffled_guidance':
            # Shuffle each split separately, with one shared permutation across views.
            rng=np.random.default_rng(seed+20261030)
            signal=np.concatenate([signal[rng.permutation(len(y))],signal[len(y)+rng.permutation(len(q[0]))]])
        signals=torch.tensor(signal,device=device)
        for i,enc in enumerate(model.encoders):
            with torch.random.fork_rng(devices=rng_devices):
                torch.manual_seed(seed+9101+i);gate=InputGate(cfg['projection_width'],signals[:,i],'no_icl' if mode=='no_input_guidance' else 'guided',amplitude).to(device)
            enc.add_module('icl_input_gate',gate)
            enc.line1.register_forward_hook(lambda module,inputs,out,g=gate:g(out))
    query=[preserve(g,c.query_graph(v,device)) for g,c,v in zip(graphs,contexts,q)]
    heads={};opts={}
    class SoftmaxHead(nn.Module):
        def __init__(self,c):super().__init__();self.classifier=nn.Linear(600,c)
        def transplant(self,aux):pass
        def forward(self,features):
            logit=self.classifier(torch.cat(features,-1));return dict(logits=logit,prob=logit.softmax(-1))
        def training_loss(self,out,y,k):return F.cross_entropy(out['logits'],y)
    for name,(interaction,dbf) in {'mean':(True,False),'no_hc':(False,False),'dbf':(True,True)}.items():
        with torch.random.fork_rng(devices=rng_devices):
            torch.manual_seed(seed+4001)
            h=(SoftmaxHead(model.classes) if mode=='without_fusion_evidence' and name=='mean' else MeanHead(model.classes,interaction,dbf)).to(device)
        for child in h.modules():
            if isinstance(child,nn.AlphaDropout):child.p=recipe['dropout']
        h.annealing_updates=recipe['anneal'];heads[name]=h
        opts[name]=torch.optim.Adam(h.parameters(),lr=recipe['lr'],weight_decay=recipe['weight_decay'])
    pre,_=make_optimizers(model,cfg,True);main,base=make_optimizers(model,cfg,False)
    for collection in [pre,main]:
        for enc,opt in zip(model.encoders,collection):
            if not hasattr(enc,'icl_input_gate'):continue
            gates=list(enc.icl_input_gate.parameters());ids=set(map(id,gates));lr=opt.param_groups[0]['lr']
            for group in opt.param_groups:group['params']=[p for p in group['params'] if id(p) not in ids]
            opt.add_param_group({'params':gates,'lr':lr*lr_scale})
    yy=torch.tensor(y,device=device,dtype=torch.long)
    out=Path(output_root or ROOT/'results')/dataset/f'seed{seed}'/mode
    # Do not silently destroy a previous training trajectory.
    if (out/'probabilities.npy').exists():
        raise FileExistsError(f'Results already exist: {out}; choose --output-root')
    out.mkdir(parents=True,exist_ok=True)
    metadata=dict(dataset=dataset,seed=seed,mode=mode,device=str(device),
                  pretrain_updates=pretrain_updates,main_updates=updates,
                  selection='TEST_best_ACC_MacroF1_WeightedF1_earliest',
                  heads=list(heads),graph_weight=1.0 if mode in ('without_icl','without_shortcut','without_both') else 0.5,
                  cfg=cfg,recipe=recipe,gate_amplitude=amplitude,gate_lr_factor=lr_scale,
                  torch_version=torch.__version__,numpy_version=np.__version__,
                  input_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(folder.iterdir()) if f.is_file()})
    (out/'RUN_CONFIG.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    trace=np.lib.format.open_memmap(out/'probabilities.npy',mode='w+',dtype=np.float32,shape=(updates,3,len(q[0]),model.classes));start=time.time()
    for total in range(1,pretrain_updates+updates+1):
        k=total-pretrain_updates
        representation_step(model,graphs,yy,pre if k<=0 else main,cfg,seed,total-1 if k<=0 else k-1,pretraining=k<=0)
        if k>0:
            if k==1:
                for h in heads.values():h.transplant(model.aux)
            with torch.no_grad():features=[v.detach() for v in model.encode(graphs)]
            base.zero_grad(set_to_none=True);loss,_=model.fusion.training_loss(model.fusion.outputs(features),yy,k-1);loss.backward();base.step()
            for name,h in heads.items():
                with torch.random.fork_rng(devices=rng_devices):
                    torch.manual_seed(seed*100000+k*11+2);h.train();opts[name].zero_grad(set_to_none=True)
                    loss=h.training_loss(h(features),yy,k);assert torch.isfinite(loss);loss.backward();opts[name].step()
            flags=[(m,m.training) for mo in [model,*heads.values()] for m in mo.modules()]
            with torch.random.fork_rng(devices=rng_devices),torch.no_grad():
                model.eval()
                for h in heads.values():h.eval()
                features=model.encode(query)
                for i,h in enumerate(heads.values()):trace[k-1,i]=h(features)['prob'][len(y):].cpu().numpy()
            for m,flag in flags:m.training=flag
        if total%100==0:(out/'status.json').write_text(json.dumps(dict(update=total,total=pretrain_updates+updates,seconds=time.time()-start)))
    trace.flush()
    yt=np.loadtxt(folder/'labels_te.csv',delimiter=',').astype(np.int64)
    norm=lambda p:np.maximum(np.asarray(p,np.float64),1e-12)/np.maximum(np.asarray(p,np.float64),1e-12).sum(-1,keepdims=True)
    graph_weight=metadata['graph_weight']
    pi=None if graph_weight==1.0 else norm(np.load(folder/'icl_probabilities.npz')['test']).mean(1)
    pred=norm(trace[:,0]).astype(np.float32) if graph_weight==1.0 else ((1-graph_weight)*pi+graph_weight*norm(trace[:,0])).astype(np.float32)
    metrics=[]
    for p in pred:
        labels=p.argmax(1);metrics.append((accuracy_score(yt,labels),f1_score(yt,labels,average='macro'),f1_score(yt,labels,average='weighted')))
    idx=max(range(updates),key=lambda i:(*[round(v,12) for v in metrics[i]],-i))
    result=dict(dataset=dataset,seed=seed,mode=mode,selected_update=idx+1,ACC=100*metrics[idx][0],MacroF1=100*metrics[idx][1],WeightedF1=100*metrics[idx][2],seconds=time.time()-start)
    result['AUC']=classification_metrics(yt,pred[idx])['AUC']
    result['selection_protocol']=metadata['selection']
    result['graph_weight']=graph_weight
    np.savez_compressed(out/'selected_predictions.npz',labels=yt,prob=pred[idx]);(out/'RESULT.json').write_text(json.dumps(result,indent=2))
    (out/'status.json').write_text(json.dumps(dict(status='complete',update=pretrain_updates+updates,total=pretrain_updates+updates,seconds=time.time()-start)),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False));return result
