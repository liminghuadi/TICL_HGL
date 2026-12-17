from __future__ import annotations
import math, random, sys, json, hashlib, time
from pathlib import Path
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch.nn import init
RELATIONS = {'belongs_sam': ('gen', 'sam'), 'have_gen': ('sam', 'gen'), 'ingen': ('gen', 'gen'), 'insam': ('sam', 'sam')}

@dataclass
class Relation:
    adjacency: torch.Tensor
    src_norm: torch.Tensor
    dst_norm: torch.Tensor

    def to(self, device: torch.device | str) -> 'Relation':
        return Relation(self.adjacency.to(device), self.src_norm.to(device), self.dst_norm.to(device))

@dataclass
class HeteroGraph:
    sam: torch.Tensor
    gen: torch.Tensor
    relations: Dict[str, Relation]
    targets: torch.Tensor

    def to(self, device: torch.device | str) -> 'HeteroGraph':
        return HeteroGraph(self.sam.to(device), self.gen.to(device), {k: v.to(device) for k, v in self.relations.items()}, self.targets.to(device))

    def with_inputs(self, sam: torch.Tensor, gen: torch.Tensor) -> 'HeteroGraph':
        if sam.shape != self.sam.shape or gen.shape != self.gen.shape:
            raise ValueError('Node feature shapes cannot change in an augmentation.')
        return HeteroGraph(sam, gen, self.relations, self.targets)

def relation(src, dst, n_src: int, n_dst: int) -> Relation:
    src = torch.as_tensor(np.asarray(src, dtype=np.int64))
    dst = torch.as_tensor(np.asarray(dst, dtype=np.int64))
    if src.numel() != dst.numel():
        raise ValueError('Source/destination edge lengths differ.')
    indices = torch.stack([dst, src])
    adj = torch.sparse_coo_tensor(indices, torch.ones(src.numel()), (n_dst, n_src)).coalesce()
    if adj._nnz() and (not torch.all(adj.values() == 1)):
        raise ValueError('Duplicate relation edges found.')
    sn = torch.bincount(src, minlength=n_src).clamp_min(1).float().pow(-0.5)
    dn = torch.bincount(dst, minlength=n_dst).clamp_min(1).float().pow(-0.5)
    return Relation(adj, sn[:, None], dn[:, None])

class GraphContext:
    """Graph container factory only; does not fit statistics or create molecular edges."""

    @staticmethod
    def _make(sam, gen, ss_s, ss_d, sg_s, sg_g, gg_s, gg_d, targets):
        ns, ng = (len(sam), len(gen))
        rel = {'insam': relation(ss_s, ss_d, ns, ns), 'have_gen': relation(sg_s, sg_g, ns, ng), 'belongs_sam': relation(sg_g, sg_s, ng, ns), 'ingen': relation(gg_s, gg_d, ng, ng)}
        return HeteroGraph(torch.as_tensor(np.ascontiguousarray(sam), dtype=torch.float32), torch.as_tensor(np.ascontiguousarray(gen), dtype=torch.float32), rel, torch.as_tensor(targets, dtype=torch.long))

def cosine_distance_torch(x1, x2=None, eps=1e-08):
    x2 = x1 if x2 is None else x2
    w1 = x1.norm(p=2, dim=1, keepdim=True)
    w2 = w1 if x2 is x1 else x2.norm(p=2, dim=1, keepdim=True)
    return 1 - torch.mm(x1, x2.t()) / (w1 * w2.t()).clamp(min=eps)

def to_sparse(x):
    x_typename = torch.typename(x).split('.')[-1]
    sparse_tensortype = getattr(torch.sparse, x_typename)
    indices = torch.nonzero(x)
    if len(indices.shape) == 0:
        return sparse_tensortype(*x.shape)
    indices = indices.t()
    values = x[tuple((indices[i] for i in range(indices.shape[0])))]
    data = []
    data.append(indices)
    data.append(values)
    return data[0]

def cal_adj_mat_parameter(edge_per_node, data, metric='cosine'):
    assert metric == 'cosine', 'Only cosine distance implemented'
    dist = cosine_distance_torch(data, data)
    parameter = torch.sort(dist.reshape(-1)).values[edge_per_node * data.shape[0]]
    return np.ndarray.item(parameter.data.cpu().numpy())

def graph_from_dist_tensor(dist, parameter, self_dist=True):
    if self_dist:
        assert dist.shape[0] == dist.shape[1], 'Input is not pairwise dist matrix'
    g = (dist <= parameter).float()
    if self_dist:
        diag_idx = np.diag_indices(g.shape[0])
        g[diag_idx[0], diag_idx[1]] = 0
    return g

def gen_adj_mat_tensor(data, parameter, metric='cosine'):
    assert metric == 'cosine', 'Only cosine distance implemented'
    dist = cosine_distance_torch(data, data)
    g = graph_from_dist_tensor(dist, parameter, self_dist=True)
    if metric == 'cosine':
        adj = 1 - dist
    else:
        raise NotImplementedError
    adj = adj * g
    adj_T = adj.transpose(0, 1)
    I = torch.eye(adj.shape[0],device=data.device,dtype=data.dtype)
    adj = adj + adj_T * (adj_T > adj).float() - adj * (adj_T > adj).float()
    adj = F.normalize(adj + I, p=1)
    adj = to_sparse(adj)
    return adj

def gen_test_adj_mat_tensor(data, trte_idx, parameter, metric='cosine'):
    assert metric == 'cosine', 'Only cosine distance implemented'
    adj = torch.zeros((data.shape[0], data.shape[0]),device=data.device,dtype=data.dtype)
    num_tr = len(trte_idx['tr'])
    dist_tr2te = cosine_distance_torch(data[trte_idx['tr']], data[trte_idx['te']])
    g_tr2te = graph_from_dist_tensor(dist_tr2te, parameter, self_dist=False)
    if metric == 'cosine':
        adj[:num_tr, num_tr:] = 1 - dist_tr2te
    else:
        raise NotImplementedError
    adj[:num_tr, num_tr:] = adj[:num_tr, num_tr:] * g_tr2te
    dist_te2tr = cosine_distance_torch(data[trte_idx['te']], data[trte_idx['tr']])
    g_te2tr = graph_from_dist_tensor(dist_te2tr, parameter, self_dist=False)
    if metric == 'cosine':
        adj[num_tr:, :num_tr] = 1 - dist_te2tr
    else:
        raise NotImplementedError
    adj[num_tr:, :num_tr] = adj[num_tr:, :num_tr] * g_te2tr
    adj_T = adj.transpose(0, 1)
    I = torch.eye(adj.shape[0],device=data.device,dtype=data.dtype)
    adj = adj + adj_T * (adj_T > adj).float() - adj * (adj_T > adj).float()
    adj = F.normalize(adj + I, p=1)
    adj = to_sparse(adj)
    return adj
source_utils = sys.modules[__name__]
cuda = False

class SourceContext:

    def __init__(self, x, adj, params, device='cpu'):
        self.x = np.ascontiguousarray(x, dtype=np.float32)
        self.adj = np.ascontiguousarray(adj, dtype=np.float32)
        self.n, self.p = self.x.shape
        self.params = dict(params)
        if self.adj.shape != (self.p, self.p):
            raise ValueError('Gene adjacency shape mismatch')
        z = int(params['sample_edges'])
        if not 1 <= z < self.n:
            raise ValueError('Need 1 <= sample_edges < n_train')
        self.graph_device = str(device)
        xt = torch.as_tensor(self.x, device=device)
        source_utils.cuda = str(device).startswith('cuda')
        self.tau = source_utils.cal_adj_mat_parameter(z, xt)
        ss = source_utils.gen_adj_mat_tensor(xt, self.tau).detach().cpu().numpy()
        self.ss_s, self.ss_d = (ss[0], ss[1])
        self.sg_s, self.sg_g = np.where(self.x > params['sample_gene_threshold'])
        self.gg_s, self.gg_d = np.where(self.adj > params['gene_threshold'])
        self.gene_provenance = 'uploaded_precomputed_UNKNOWN_FIT_SCOPE'
        self._fit = GraphContext._make(self.x, self.x.T, self.ss_s, self.ss_d, self.sg_s, self.sg_g, self.gg_s, self.gg_d, np.arange(self.n))

    def fit_graph(self, device='cpu'):
        return self._fit.to(device)

    def query_graph(self, q, device='cpu'):
        q = np.ascontiguousarray(q, dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != self.p or len(q) == 0 or (not np.isfinite(q).all()):
            raise ValueError('Invalid query matrix')
        allx = np.concatenate([self.x, q])
        nall = len(allx)
        source_utils.cuda = str(device).startswith('cuda')
        ids = {'tr': list(range(self.n)), 'te': list(range(self.n, nall))}
        ss = source_utils.gen_test_adj_mat_tensor(torch.as_tensor(allx, device=device), ids, self.tau).cpu().numpy()
        sg_s, sg_g = np.where(allx > self.params['sample_gene_threshold'])
        return GraphContext._make(allx, self.x.T, ss[0], ss[1], sg_s, sg_g, self.gg_s, self.gg_d, np.arange(self.n, nall)).to(device)

def preserve(fit, query):
    module = sys.modules[type(query).__module__]
    n = len(query.sam)
    a = fit.relations['insam'].adjacency.coalesce().indices().cpu().numpy()
    b = query.relations['insam'].adjacency.coalesce().indices().cpu().numpy()
    union = np.unique(np.concatenate([b[0] * n + b[1], a[0] * n + a[1]]))
    dst, src = (union // n, union % n)
    rels = dict(query.relations)
    rels['insam'] = module.relation(src, dst, n, n).to(query.sam.device)
    return module.HeteroGraph(query.sam, query.gen, rels, query.targets)
ROOT = Path(__file__).resolve().parent
CONFIGS = {'BRCA': {'cfg': {'protocol': 'source_last', 'backend': 'sparse', 'projection_width': 500, 'hidden': [400, 300, 200], 'dropout': 0.5, 'attention_heads': 8, 'projector_dim': 64, 'pretrain_epochs': 500, 'main_updates': 1201, 'lr_pretrain': 0.0005, 'lr_encoder': 0.0005, 'lr_fusion': 0.0005, 'weight_decay': 0.0, 'encoder_class_weights': 'source_frequency', 'grad_clip': None, 'scheduler': 'none', 'scaler': 'none', 'val_fraction': 0.0, 'graph': {'sample_edges': 10, 'sample_gene_threshold': 0.9, 'gene_threshold': 0.08}, 'gene_graph': 'supplied_required', 'query_graph': 'source_joint_no_fitfit', 'lambda_intra': 0.05, 'lambda_inter': 0.05, 'contrast_ramp_epochs': 30, 'reliability_warmup_epochs': 30, 'feature_mask_probability': 0.1, 'temperature': 0.2, 'exclude_same_class_negatives': True, 'pair_weight_floor': 0.1, 'normalize_pair_weights': True, 'gate_floor': 0.1, 'edl_score': 'vacuity_entropy', 'edl_kl_max': 0.01, 'edl_anneal_epochs': 100, 'residual_gamma': 1.0, 'threads': 2, 'deterministic': True, 'log_interval': 50, 'experiment_kind': 'source_aligned_training'}, 'recipe': {'name': 'default', 'lr': 0.0005, 'weight_decay': 0.0, 'dropout': 0.3, 'anneal': 50}, 'n_train': 612, 'classes': 5, 'n_groups': 563}, 'ROSMAP': {'cfg': {'protocol': 'source_last', 'backend': 'sparse', 'projection_width': 200, 'hidden': [200, 200, 200], 'dropout': 0.5, 'attention_heads': 8, 'projector_dim': 64, 'pretrain_epochs': 500, 'main_updates': 1201, 'lr_pretrain': 0.0005, 'lr_encoder': 0.0005, 'lr_fusion': 0.0005, 'weight_decay': 0.0, 'encoder_class_weights': 'source_frequency', 'grad_clip': None, 'scheduler': 'none', 'scaler': 'none', 'val_fraction': 0.0, 'graph': {'sample_edges': 2, 'sample_gene_threshold': 0.9, 'gene_threshold': 0.08}, 'gene_graph': 'supplied_required', 'query_graph': 'source_joint_no_fitfit', 'lambda_intra': 0.05, 'lambda_inter': 0.05, 'contrast_ramp_epochs': 30, 'reliability_warmup_epochs': 30, 'feature_mask_probability': 0.1, 'temperature': 0.2, 'exclude_same_class_negatives': True, 'pair_weight_floor': 0.1, 'normalize_pair_weights': True, 'gate_floor': 0.1, 'edl_score': 'vacuity_entropy', 'edl_kl_max': 0.01, 'edl_anneal_epochs': 100, 'residual_gamma': 1.0, 'threads': 2, 'deterministic': True, 'log_interval': 50, 'experiment_kind': 'source_aligned_training'}, 'recipe': {'name': 'regularized', 'lr': 0.0005, 'weight_decay': 0.0001, 'dropout': 0.3, 'anneal': 200}, 'n_train': 245, 'classes': 2, 'n_groups': 245}, 'LGG': {'cfg': {'protocol': 'source_last', 'backend': 'sparse', 'projection_width': 500, 'hidden': [400, 300, 200], 'dropout': 0.5, 'attention_heads': 8, 'projector_dim': 64, 'pretrain_epochs': 500, 'main_updates': 1201, 'lr_pretrain': 0.0005, 'lr_encoder': 0.0005, 'lr_fusion': 0.0005, 'weight_decay': 0.0, 'encoder_class_weights': 'source_frequency', 'grad_clip': None, 'scheduler': 'none', 'scaler': 'none', 'val_fraction': 0.0, 'graph': {'sample_edges': 10, 'sample_gene_threshold': 0.9, 'gene_threshold': 0.08}, 'gene_graph': 'supplied_required', 'query_graph': 'source_joint_no_fitfit', 'lambda_intra': 0.05, 'lambda_inter': 0.05, 'contrast_ramp_epochs': 30, 'reliability_warmup_epochs': 30, 'feature_mask_probability': 0.1, 'temperature': 0.2, 'exclude_same_class_negatives': True, 'pair_weight_floor': 0.1, 'normalize_pair_weights': True, 'gate_floor': 0.1, 'edl_score': 'vacuity_entropy', 'edl_kl_max': 0.01, 'edl_anneal_epochs': 100, 'residual_gamma': 1.0, 'threads': 2, 'deterministic': True, 'log_interval': 50, 'experiment_kind': 'source_aligned_training'}, 'recipe': {'name': 'fast_head', 'lr': 0.001, 'weight_decay': 0.0, 'dropout': 0.3, 'anneal': 50}, 'n_train': 357, 'classes': 2, 'n_groups': 357}, 'GBM': {'cfg': {'protocol': 'source_last', 'backend': 'sparse', 'projection_width': 500, 'hidden': [400, 300, 200], 'dropout': 0.5, 'attention_heads': 8, 'projector_dim': 64, 'pretrain_epochs': 500, 'main_updates': 1201, 'lr_pretrain': 0.0005, 'lr_encoder': 0.0005, 'lr_fusion': 0.0005, 'weight_decay': 0.0, 'encoder_class_weights': 'source_frequency', 'grad_clip': None, 'scheduler': 'none', 'scaler': 'none', 'val_fraction': 0.0, 'graph': {'sample_edges': 10, 'sample_gene_threshold': 0.9, 'gene_threshold': 0.08}, 'gene_graph': 'supplied_required', 'query_graph': 'source_joint_no_fitfit', 'lambda_intra': 0.05, 'lambda_inter': 0.05, 'contrast_ramp_epochs': 30, 'reliability_warmup_epochs': 30, 'feature_mask_probability': 0.1, 'temperature': 0.2, 'exclude_same_class_negatives': True, 'pair_weight_floor': 0.1, 'normalize_pair_weights': True, 'gate_floor': 0.1, 'edl_score': 'vacuity_entropy', 'edl_kl_max': 0.01, 'edl_anneal_epochs': 100, 'residual_gamma': 1.0, 'threads': 2, 'deterministic': True, 'log_interval': 50, 'experiment_kind': 'source_aligned_training'}, 'recipe': {'name': 'default', 'lr': 0.0005, 'weight_decay': 0.0, 'dropout': 0.3, 'anneal': 50}, 'n_train': 219, 'classes': 4, 'n_groups': 219}}
PROFILES = {'ROSMAP': (0.25, 0.25), 'BRCA': (0.1, 1.0), 'LGG': (0.25, 0.25), 'GBM': (0.1, 1.0)}
