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
from utils import RELATIONS, HeteroGraph, Relation
BASE = {'confidence': 'tcp_raw', 'contrast': False, 'residual': False, 'pair_weighting': 'uniform', 'fusion': 'attention'}
VARIANTS = {'mohgcn_control': dict(BASE), 'residual_only': dict(BASE, residual=True), 'contrast_only': dict(BASE, contrast=True), 'edl_only': dict(BASE, confidence='edl'), 'edl_residual': dict(BASE, confidence='edl', residual=True), 'ordinary_combo': dict(BASE, confidence='edl', residual=True, contrast=True), 'route_a': dict(BASE, confidence='edl', residual=True, contrast=True, pair_weighting='reliability'), 'route_a_shuffled': dict(BASE, confidence='edl', residual=True, contrast=True, pair_weighting='shuffle'), 'tcp_sigmoid_control': dict(BASE, confidence='tcp_sigmoid'), 'route_a_tcp': dict(BASE, residual=True, contrast=True, pair_weighting='reliability'), 'concat': dict(BASE, fusion='concat'), 'late_mean': dict(BASE, fusion='mean'), 'single_1': dict(BASE, fusion='single_1'), 'single_2': dict(BASE, fusion='single_2'), 'single_3': dict(BASE, fusion='single_3')}

class ScaledDotProductAttention(nn.Module):
    """
    Scaled dot-product attention
    """

    def __init__(self, d_model, d_k, d_v, h, dropout=0.5):
        """
        :param d_model: Output dimensionality of the model
        :param d_k: Dimensionality of queries and keys
        :param d_v: Dimensionality of values
        :param h: Number of heads
        """
        super(ScaledDotProductAttention, self).__init__()
        self.fc_q = nn.Linear(d_model, h * d_k)
        self.fc_k = nn.Linear(d_model, h * d_k)
        self.fc_v = nn.Linear(d_model, h * d_v)
        self.fc_o = nn.Linear(h * d_v, d_model)
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v
        self.h = h
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, queries, keys, values, attention_mask=None, attention_weights=None):
        """
        Computes
        :param queries: Queries (b_s, nq, d_model)
        :param keys: Keys (b_s, nk, d_model)
        :param values: Values (b_s, nk, d_model)
        :param attention_mask: Mask over attention values (b_s, h, nq, nk). True indicates masking.
        :param attention_weights: Multiplicative weights for attention values (b_s, h, nq, nk).
        :return:
        """
        b_s, nq = queries.shape[:2]
        nk = keys.shape[1]
        q = self.fc_q(queries).view(b_s, nq, self.h, self.d_k).permute(0, 2, 1, 3)
        k = self.fc_k(keys).view(b_s, nk, self.h, self.d_k).permute(0, 2, 3, 1)
        v = self.fc_v(values).view(b_s, nk, self.h, self.d_v).permute(0, 2, 1, 3)
        att = torch.matmul(q, k) / np.sqrt(self.d_k)
        if attention_weights is not None:
            att = att * attention_weights
        if attention_mask is not None:
            att = att.masked_fill(attention_mask, -np.inf)
        att = torch.softmax(att, -1)
        att = self.dropout(att)
        out = torch.matmul(att, v).permute(0, 2, 1, 3).contiguous().view(b_s, nq, self.h * self.d_v)
        out = self.fc_o(out)
        return out

def xavier_init(m):
    if type(m) == nn.Linear:
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.0)

class LinearLayer(nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.clf = nn.Sequential(nn.Linear(in_dim, out_dim))
        self.clf.apply(xavier_init)

    def forward(self, x):
        x = self.clf(x)
        return x

class TCP(nn.Module):

    def __init__(self, in_dim, hidden_dim, num_class, dropout):
        super().__init__()
        self.views = len(in_dim)
        self.classes = num_class
        self.dropout = dropout
        self.TCPConfidenceLayer = nn.ModuleList([LinearLayer(hidden_dim[0], 1) for _ in range(self.views)])
        self.TCPClassifierLayer = nn.ModuleList([LinearLayer(hidden_dim[0], num_class) for _ in range(self.views)])
        self.selfattentionLayer = Self_attention(hidden_dim[0])
        self.MMClasifier = []
        for layer in range(1, len(hidden_dim) - 1):
            self.MMClasifier.append(LinearLayer(self.views * hidden_dim[0], hidden_dim[layer]))
            self.MMClasifier.append(nn.ReLU())
            self.MMClasifier.append(nn.Dropout(p=dropout))
        if len(self.MMClasifier):
            self.MMClasifier.append(LinearLayer(hidden_dim[-1], num_class))
        else:
            self.MMClasifier.append(LinearLayer(self.views * hidden_dim[-1], num_class))
        self.MMClasifier = nn.Sequential(*self.MMClasifier)

    def forward(self, feature, label=None, infer=False):
        criterion = torch.nn.CrossEntropyLoss(reduction='none')
        TCPLogit, TCPConfidence = (dict(), dict())
        all_cord = []
        for view in range(self.views):
            feature[view] = F.relu(feature[view])
            feature[view] = F.dropout(feature[view], self.dropout, training=self.training)
            TCPLogit[view] = self.TCPClassifierLayer[view](feature[view])
            TCPConfidence[view] = self.TCPConfidenceLayer[view](feature[view])
            feature[view] = feature[view] * TCPConfidence[view]
            all_cord.append(feature[view])
        MMfeature = self.selfattentionLayer(all_cord)
        MMlogit = self.MMClasifier(MMfeature)
        if infer:
            return MMlogit
        MMLoss = torch.mean(criterion(MMlogit, label))
        for view in range(self.views):
            pred = F.softmax(TCPLogit[view], dim=1)
            p_target = torch.gather(input=pred, dim=1, index=label.unsqueeze(dim=1)).view(-1)
            confidence_loss = torch.mean(F.mse_loss(TCPConfidence[view].view(-1), p_target) + criterion(TCPLogit[view], label))
            MMLoss = MMLoss + confidence_loss
        return (MMLoss, MMlogit)

    def infer(self, data_list):
        MMlogit = self.forward(data_list, infer=True)
        return MMlogit

class Classifier_1(nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.clf = nn.Sequential(nn.Linear(in_dim, out_dim))
        self.clf.apply(xavier_init)

    def forward(self, x):
        x = self.clf(x)
        return x

class Self_attention(nn.Module):

    def __init__(self, dim_he_list):
        super().__init__()
        self.ScaledDotProductAttention = ScaledDotProductAttention(d_model=dim_he_list, d_k=dim_he_list, d_v=dim_he_list, h=8)
        self.ScaledDotProductAttention.apply(xavier_init)
        self.dropout = 0.5

    def forward(self, in_list):
        num_view = len(in_list)
        num_sam = in_list[0].shape[0]
        num_feat = in_list[0].shape[1]
        if num_view == 3:
            out_feat = torch.stack([in_list[0], in_list[1], in_list[2]], dim=1)
        if num_view == 2:
            out_feat = torch.stack([in_list[0], in_list[1]], dim=1)
        if num_view == 1:
            out_feat = in_list[0]
        SA_out_feat = self.ScaledDotProductAttention(out_feat, out_feat, out_feat)
        SA_out_feat = F.leaky_relu(SA_out_feat, 0.25)
        SA_out_feat = F.dropout(SA_out_feat, self.dropout, training=self.training)
        SA_out_feat = SA_out_feat.reshape(-1, num_view * num_feat)
        return SA_out_feat

def evidence_stats(logits, mode='vacuity_entropy'):
    alpha = F.softplus(logits.float()) + 1.0
    strength = alpha.sum(-1, keepdim=True)
    prob = alpha / strength
    vacuity = alpha.shape[-1] / strength.squeeze(-1)
    entropy = -(prob * prob.clamp_min(1e-12).log()).sum(-1) / math.log(alpha.shape[-1])
    reliability = 1 - vacuity
    if mode == 'vacuity_entropy':
        reliability = reliability * (1 - entropy).clamp(0, 1)
    elif mode != 'vacuity':
        raise ValueError('Unknown evidence score.')
    return (alpha, prob, vacuity, entropy, reliability.clamp(0, 1))

def edl_loss(alpha, y, kl_coefficient):
    """Dirichlet expected CE + KL(tilde_alpha || uniform Dirichlet).
    tilde_alpha removes the evidence for the correct class from KL shrinkage.
    Softplus evidence and KL coefficient are declared recipe choices.
    """
    a = alpha.float()
    k = a.shape[-1]
    if k < 2:
        raise ValueError('Classification requires at least two classes.')
    if not torch.isfinite(a).all() or torch.any(a < 1):
        raise ValueError('Invalid Dirichlet alpha.')
    ce = torch.digamma(a.sum(-1)) - torch.digamma(a.gather(1, y[:, None]).squeeze(1))
    one = F.one_hot(y, k).to(a.dtype)
    t = one + (1 - one) * a
    ts = t.sum(-1)
    kl = torch.lgamma(ts) - torch.lgamma(t).sum(-1) - torch.lgamma(a.new_tensor(float(k))) + ((t - 1) * (torch.digamma(t) - torch.digamma(ts[:, None]))).sum(-1)
    return (ce + kl_coefficient * kl).mean()

class GraphConv(nn.Module):
    """PyTorch COO implementation of unweighted DGL GraphConv(norm='both').
    Parameter names/shapes match the uploaded DGL weights: weight [in,out].
    Degree factors are applied in the same source/target order as GraphConv.
    """

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, r: Relation, x):
        x = x * r.src_norm
        if x.shape[1] > self.weight.shape[1]:
            out = torch.sparse.mm(r.adjacency, x @ self.weight)
        else:
            out = torch.sparse.mm(r.adjacency, x) @ self.weight
        return out * r.dst_norm + self.bias

class HeteroConv(nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.mods = nn.ModuleDict({r: GraphConv(in_dim, out_dim) for r in RELATIONS})

    def forward(self, g, h):
        accum = {'gen': [], 'sam': []}
        for rel in sorted(RELATIONS, key=lambda r: (RELATIONS[r][0], r, RELATIONS[r][1])):
            src, dst = RELATIONS[rel]
            accum[dst].append(self.mods[rel](g.relations[rel], h[src]))
        return {k: torch.stack(v, dim=0).sum(dim=0) for k, v in accum.items()}

class HGCN_convolution(nn.Module):

    def __init__(self, in_dim, hidden, dropout):
        super().__init__()
        self.dropout = dropout
        self.conv1 = HeteroConv(in_dim, hidden[0])
        self.conv2 = HeteroConv(hidden[0], hidden[1])
        self.conv3 = HeteroConv(hidden[1], hidden[2])

    def forward(self, g, h):
        for layer in [self.conv1, self.conv2, self.conv3]:
            h = layer(g, h)
            h = {k: F.dropout(F.leaky_relu(v, 0.25), self.dropout, training=self.training) for k, v in h.items()}
        return h

class HGCN(nn.Module):

    def __init__(self, p, n_fit, cfg):
        super().__init__()
        self.line1 = LinearLayer(p, cfg['projection_width'])
        self.line2 = LinearLayer(n_fit, cfg['projection_width'])
        self.HGCN_convolution = HGCN_convolution(cfg['projection_width'], cfg['hidden'], cfg['dropout'])

    def forward(self, g: HeteroGraph):
        h = {'sam': self.line1(g.sam), 'gen': self.line2(g.gen)}
        return self.HGCN_convolution(g, h)

class Fusion(TCP):
    """Retains full-width 8-head CMAtt and source-compatible TCP parameter names.

    There is NO nn.MultiheadAttention replacement, SE/global module, or hidden
    dimension change between ablations. In EDL variants the existing per-view
    TCP classifier slots are reused as evidence-logit heads. Unused confidence
    linear layers are retained only for identical common initialization/loading.
    """

    def __init__(self, width, classes, cfg, variant):
        super().__init__([width] * 3, [width], classes, cfg['dropout'])
        self.cfg = cfg
        self.spec = VARIANTS[variant]
        self.variant = variant
        self.selfattentionLayer.dropout = cfg['dropout']
        self.selfattentionLayer.ScaledDotProductAttention.dropout.p = cfg['dropout']

    def view_outputs(self, features):
        hs = []
        logits = []
        probs = []
        reliabilities = []
        gates = []
        alphas = []
        us = []
        ents = []
        for m, h in enumerate(features):
            h = F.dropout(F.relu(h), self.dropout, training=self.training)
            logit = self.TCPClassifierLayer[m](h)
            if self.spec['confidence'] == 'edl':
                alpha, p, u, ent, rho = evidence_stats(logit, self.cfg['edl_score'])
                gate = (self.cfg['gate_floor'] + (1 - self.cfg['gate_floor']) * rho).detach()
            else:
                alpha = None
                p = F.softmax(logit, dim=1)
                raw = self.TCPConfidenceLayer[m](h).squeeze(1)
                gate = raw.sigmoid() if self.spec['confidence'] == 'tcp_sigmoid' else raw
                rho = gate.detach().clamp(0, 1)
                u = torch.full_like(rho, float('nan'))
                ent = -(p * p.clamp_min(1e-12).log()).sum(-1) / math.log(self.classes)
            hs.append(h)
            logits.append(logit)
            probs.append(p)
            reliabilities.append(rho)
            gates.append(gate)
            alphas.append(alpha)
            us.append(u)
            ents.append(ent)
        return {'features': hs, 'view_logits': logits, 'view_prob': torch.stack(probs, 1), 'rho': torch.stack(reliabilities, 1), 'gate': torch.stack(gates, 1), 'alpha': alphas, 'vacuity': torch.stack(us, 1), 'entropy': torch.stack(ents, 1)}

    def outputs(self, features):
        out = self.view_outputs(features)
        raw = torch.stack(out['features'], 1)
        if self.spec['fusion'] == 'concat':
            fused = raw.flatten(1)
        else:
            weighted = [h * out['gate'][:, m, None] for m, h in enumerate(out['features'])]
            interaction = self.selfattentionLayer(weighted)
            fused = raw.flatten(1) + self.cfg['residual_gamma'] * interaction if self.spec['residual'] else interaction
        out['logits'] = self.MMClasifier(fused)
        out['prob'] = F.softmax(out['logits'], 1)
        return out

    def training_loss(self, out, y, epoch):
        fused = F.cross_entropy(out['logits'], y, reduction='none').mean()
        if self.spec['fusion'] == 'concat':
            return (fused, {'fusion_ce': float(fused.detach()), 'head_loss': 0.0})
        head = fused.new_tensor(0.0)
        total = fused
        for m, logit in enumerate(out['view_logits']):
            if self.spec['confidence'] == 'edl':
                kl = self.cfg['edl_kl_max'] * min(1.0, (epoch + 1) / max(1, self.cfg['edl_anneal_epochs']))
                part = edl_loss(out['alpha'][m], y, kl)
            else:
                target = F.softmax(logit, 1).gather(1, y[:, None]).squeeze(1)
                part = (F.mse_loss(out['gate'][:, m], target) + F.cross_entropy(logit, y, reduction='none')).mean()
            head = head + part
            total = total + part
        return (total, {'fusion_ce': float(fused.detach()), 'head_loss': float(head.detach())})

class StudyModel(nn.Module):

    def __init__(self, *args, **kwargs):
        raise RuntimeError('Use core.aligned_model.SourceAlignedModel; the v1 initialization path is removed.')

    def encode(self, graphs, targets_only=False):
        out = []
        for enc, g in zip(self.encoders, graphs):
            h = enc(g)['sam']
            out.append(h[g.targets] if targets_only else h)
        return out

    def predict_features(self, hs):
        if self.spec['fusion'] == 'mean' or self.spec['fusion'].startswith('single_'):
            ps = torch.stack([F.softmax(c(h), 1) for c, h in zip(self.aux, hs)], 1)
            prob = ps.mean(1) if self.spec['fusion'] == 'mean' else ps[:, int(self.spec['fusion'][-1]) - 1]
            zeros = prob.new_zeros((len(prob), 3))
            return {'prob': prob, 'view_prob': ps, 'rho': ps.max(-1).values, 'gate': torch.ones_like(zeros), 'vacuity': torch.full_like(zeros, float('nan')), 'entropy': -(ps * ps.clamp_min(1e-12).log()).sum(-1) / math.log(self.classes)}
        return self.fusion.outputs(hs)

    def parameter_report(self):
        count = lambda m: sum((p.numel() for p in m.parameters()))
        return {'total_instantiated': count(self), 'encoders': count(self.encoders), 'auxiliary_heads': count(self.aux), 'fusion': count(self.fusion), 'projectors': count(self.projectors), 'note': 'Unused TCP confidence slots retained in EDL and unused fusion slots in mean/single controls; total is not active FLOPs.'}

class SourceAlignedModel(StudyModel):

    def __init__(self, dims, n_fit, classes, cfg, variant, seed):
        nn.Module.__init__(self)
        if len(dims) != 3:
            raise ValueError('Exactly three aligned omics are required')
        self.cfg = cfg
        self.variant = variant
        self.spec = VARIANTS[variant]
        self.classes = classes
        self.encoders = nn.ModuleList()
        self.aux = nn.ModuleList()
        self.projectors = nn.ModuleList()
        for p in dims:
            enc = HGCN(p, n_fit, cfg)
            self.encoders.append(enc)
            self.aux.append(Classifier_1(cfg['hidden'][-1], classes))
        self.fusion = Fusion(cfg['hidden'][-1], classes, cfg, variant)
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed + 3001)
            if self.spec['contrast']:
                for _ in dims:
                    p = nn.Linear(cfg['hidden'][-1], cfg['projector_dim'])
                    p.apply(xavier_init)
                    self.projectors.append(p)

    def encode(self, graphs, targets_only=False):
        out = []
        for enc, g in zip(self.encoders, graphs):
            h = enc(g)['sam']
            out.append(h[g.targets] if targets_only else h)
        return out

def dense_forward(self, relation, x):
    adjacency = getattr(relation, '_dense_adjacency', None)
    if adjacency is None:
        adjacency = relation.adjacency.to_dense()
        relation._dense_adjacency = adjacency
    x = x * relation.src_norm
    if x.shape[1] > self.weight.shape[1]:
        out = adjacency @ (x @ self.weight)
    else:
        out = adjacency @ x @ self.weight
    return out * relation.dst_norm + self.bias

def activate_dense_source_backend():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    GraphConv.forward = dense_forward

def prior_features(p):
    e = -(p * p.log()).sum(-1) / np.log(p.shape[-1])
    pairs = []
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        x, y = (p[:, a], p[:, b])
        mid = 0.5 * (x + y)
        pairs.append(0.5 * ((x * (x.log() - mid.log())).sum(-1) + (y * (y.log() - mid.log())).sum(-1)) / np.log(2))
    return torch.cat([p.flatten(1), e, torch.stack(pairs, -1)], -1)

class PriorScorer(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * c + 6, 16), nn.GELU(), nn.Linear(16, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, p):
        return self.net(prior_features(p)).softmax(-1)

class InputGate(nn.Module):

    def __init__(self, width, signal, mode, amplitude=0.1):
        super().__init__()
        self.amplitude = amplitude
        self.mode = mode
        self.enabled = True
        self.register_buffer('signal', signal, persistent=False)
        self.net = nn.Sequential(nn.Linear(width + signal.shape[1], 32), nn.GELU(), nn.Linear(32, width))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h):
        if not self.enabled:
            return h
        s = self.signal[:len(h)]
        if self.mode == 'no_icl':
            s = torch.zeros_like(s)
        return h * (1 + self.amplitude * (2 * torch.sigmoid(self.net(torch.cat([h, s], -1))) - 1))


# Cross-omics attention, evidence prediction and losses
import math, random, sys, json, hashlib, time
from pathlib import Path
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import torch
from torch import nn, Tensor, digamma
from torch.nn import functional as F
from torch.nn import init

class DiscountedBeliefFusion(nn.Module):
    """Order-invariant DBF, with the author's epsilon placement by default.

Input is NONNEGATIVE evidence [patients, modalities, classes], not logits.
Missing views are omitted from agreement and averaging; they are not zero
evidence observations. This missing-view extension is an adaptation.
"""

    def __init__(self, conflict_power: float=1.0, epsilon: float=1e-06):
        super().__init__()
        if not math.isfinite(conflict_power) or conflict_power < 1.0:
            raise ValueError('conflict_power must be finite and >= 1')
        if not math.isfinite(epsilon) or not 0 <= epsilon < 1:
            raise ValueError('epsilon must be finite and in [0, 1)')
        self.conflict_power = conflict_power
        self.epsilon = epsilon

    def forward(self, evidence: Tensor, available: Tensor | None=None) -> dict[str, Tensor]:
        if evidence.ndim != 3 or evidence.shape[1] < 1 or evidence.shape[2] < 2:
            raise ValueError('evidence must have shape [N, M>=1, K>=2]')
        if not torch.isfinite(evidence).all() or (evidence < 0).any():
            raise ValueError('evidence must be finite and nonnegative')
        if available is None:
            available = torch.ones(evidence.shape[:2], device=evidence.device, dtype=torch.bool)
        if available.shape != evidence.shape[:2] or available.dtype != torch.bool:
            raise ValueError('available must be a boolean [N, M] mask')
        if available.device != evidence.device or not available.any(dim=1).all():
            raise ValueError('each patient needs an available view on the same device')
        k = evidence.shape[-1]
        strength = (evidence + 1).sum(-1, keepdim=True)
        belief = evidence / strength
        probability = (evidence + 1) / strength
        uncertainty = k / strength
        discrepancy = (probability[:, :, None, :] - probability[:, None, :, :]).abs().sum(-1) / 2
        certainty = 1 - uncertainty.squeeze(-1)
        conflict = discrepancy * certainty[:, :, None] * certainty[:, None, :]
        raw_agreement = (1 - (conflict + self.epsilon).pow(self.conflict_power)).clamp_min(0)
        rooted = raw_agreement.clamp_min(torch.finfo(evidence.dtype).tiny).pow(1 / self.conflict_power)
        agreement = torch.where(raw_agreement > 0, rooted, torch.zeros_like(rooted))
        agreement = torch.where(available[:, None, :], agreement, torch.ones_like(agreement))
        discount = agreement.prod(-1, keepdim=True)
        discounted_belief = belief * discount
        discounted_uncertainty = uncertainty * discount + 1 - discount
        discounted_evidence = k * discounted_belief / (discounted_uncertainty + self.epsilon)
        weights = available.to(evidence.dtype).unsqueeze(-1)
        fused_evidence = (discounted_evidence * weights).sum(1) / weights.sum(1)
        alpha = fused_evidence + 1
        return {'evidence': fused_evidence, 'probability': alpha / alpha.sum(-1, keepdim=True), 'discount': discount.squeeze(-1), 'view_probability': probability, 'view_uncertainty': uncertainty.squeeze(-1), 'discounted_uncertainty': discounted_uncertainty.squeeze(-1), 'discounted_belief': discounted_belief, 'pair_conflict': conflict}

def evidential_loss(evidence: Tensor, labels: Tensor, kl_weight: float=0.01) -> Tensor:
    """Expected log loss plus wrong-class evidence KL, for training only."""
    if labels.dtype != torch.long or labels.ndim != 1:
        raise ValueError('labels must be a one-dimensional torch.long tensor')
    if evidence.ndim != 2 or labels.shape[0] != evidence.shape[0]:
        raise ValueError('evidence and label dimensions differ')
    if not torch.isfinite(evidence).all() or (evidence < 0).any():
        raise ValueError('invalid evidence')
    if not math.isfinite(kl_weight) or kl_weight < 0:
        raise ValueError('kl_weight must be finite and nonnegative')
    alpha = evidence + 1
    y = F.one_hot(labels, evidence.shape[-1]).to(evidence.dtype)
    expected_ce = (y * (alpha.sum(-1, keepdim=True).digamma() - alpha.digamma())).sum(-1)
    wrong_alpha = y + (1 - y) * alpha
    strength = wrong_alpha.sum(-1, keepdim=True)
    k = evidence.shape[-1]
    kl = strength.lgamma().squeeze(-1) - wrong_alpha.lgamma().sum(-1)
    kl = kl - torch.lgamma(evidence.new_tensor(float(k)))
    kl = kl + ((wrong_alpha - 1) * (wrong_alpha.digamma() - strength.digamma())).sum(-1)
    return (expected_ce + kl_weight * kl).mean()

class HCMAFTrainingObjective(nn.Module):
    """Candidate loss with main-update KL warmup and explicit head normalization.

The shared conversation reports summing M view losses and one fused loss,
with KL fully active at the first main update. This class is a controlled
alternative, not a verified performance fix. Warmup follows the EDL training
mechanism in the archived DBF author loss; the CE term and head normalization
are adaptations. Keep warmup_updates=0 as a no-warmup ablation.

The caller passes MAIN updates, resetting the counter after HGCN pretraining.
It must preserve the original optimizer boundaries and patient-interaction
batch context. Inference never calls this label-dependent objective.
"""

    def __init__(self, evidential_weight: float=0.1, max_kl_weight: float=1.0, warmup_updates: int=50, normalize_heads: bool=True):
        super().__init__()
        for name, value in (('evidential_weight', evidential_weight), ('max_kl_weight', max_kl_weight)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not isinstance(warmup_updates, int) or isinstance(warmup_updates, bool) or warmup_updates < 0:
            raise ValueError('warmup_updates must be a nonnegative integer')
        self.evidential_weight = evidential_weight
        self.max_kl_weight = max_kl_weight
        self.warmup_updates = warmup_updates
        self.normalize_heads = normalize_heads

    def kl_weight_at(self, main_update: int) -> float:
        if not isinstance(main_update, int) or isinstance(main_update, bool) or main_update < 0:
            raise ValueError('main_update must be a nonnegative integer')
        fraction = min(1.0, main_update / self.warmup_updates) if self.warmup_updates else 1.0
        return self.max_kl_weight * fraction

    def forward(self, logits: Tensor, view_evidence: Tensor, fused_evidence: Tensor, labels: Tensor, main_update: int) -> dict[str, Tensor | float]:
        kl_weight = self.kl_weight_at(main_update)
        if view_evidence.ndim != 3 or view_evidence.shape[1] < 1:
            raise ValueError('view_evidence must have shape [N, M>=1, K]')
        n, m, k = view_evidence.shape
        if fused_evidence.shape != (n, k) or logits.shape != (n, k):
            raise ValueError('logits, fused evidence and view evidence dimensions differ')
        if labels.dtype != torch.long or labels.shape != (n,):
            raise ValueError('labels must have shape [N] with dtype torch.long')
        ce = F.cross_entropy(logits, labels)
        view_edl = evidential_loss(view_evidence.reshape(n * m, k), labels[:, None].expand(n, m).reshape(-1), kl_weight)
        fused_edl = evidential_loss(fused_evidence, labels, kl_weight)
        evidence_sum = m * view_edl + fused_edl
        evidence_term = evidence_sum / (m + 1) if self.normalize_heads else evidence_sum
        loss = ce + self.evidential_weight * evidence_term
        return {'loss': loss, 'classification_ce': ce, 'view_edl_mean': view_edl, 'fused_edl': fused_edl, 'evidential_term': evidence_term, 'kl_weight': kl_weight}

class CrossAttention(nn.Module):

    def __init__(self, hidden_dim, h2):
        super(CrossAttention, self).__init__()
        self.linear_q = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.linear_k = nn.Linear(h2, hidden_dim, bias=True)
        self.linear_v = nn.Linear(h2, hidden_dim, bias=True)
        self.softmax = nn.Softmax(dim=-1)
        self.linear_out = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.scale_factor = math.sqrt(hidden_dim)

    def forward(self, x1, x2):
        q = self.linear_q(x1)
        k = self.linear_k(x2)
        v = self.linear_v(x2)
        attn_weights = torch.matmul(q, k.transpose(0, 1)) / self.scale_factor
        attn_weights = self.softmax(attn_weights)
        attn_output = torch.matmul(attn_weights, v)
        output = self.linear_out(attn_output)
        return output

def author_cross_attention():
    return CrossAttention

class HGCNHCMAFHead(nn.Module):

    def __init__(self, feature_width: int=200, classes: int=2, variant: str='H0'):
        super().__init__()
        self.variant = variant
        self.classes = classes
        attention = author_cross_attention()
        self.interaction = nn.ModuleList([attention(feature_width, 3 * feature_width) for _ in range(3)])
        self.direct = nn.ModuleList([nn.Linear(feature_width, 128) for _ in range(3)])

        def branch(widths):
            layers = []
            for a, b in zip(widths, widths[1:]):
                layers.extend([nn.Linear(a, b), nn.LeakyReLU(0.01), nn.AlphaDropout(0.3)])
            return nn.Sequential(*layers)
        self.read12 = branch([feature_width, 1024, 512, 256, 128])
        self.read3 = branch([feature_width, 512, 256, 128])
        self.evidence_head = nn.Linear(128, classes)
        self.dbf = DiscountedBeliefFusion(2)
        self.refiner = None
        self.objective = HCMAFTrainingObjective(evidential_weight=0.1, max_kl_weight=0.1, warmup_updates=100)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

def kl_divergence(alpha, num_classes, device):
    ones = torch.ones([1, num_classes], dtype=torch.float32, device=device)
    sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
    first_term = torch.lgamma(sum_alpha) - torch.lgamma(alpha).sum(dim=1, keepdim=True) + torch.lgamma(ones).sum(dim=1, keepdim=True) - torch.lgamma(ones.sum(dim=1, keepdim=True))
    second_term = (alpha - ones).mul(torch.digamma(alpha) - torch.digamma(sum_alpha)).sum(dim=1, keepdim=True)
    kl = first_term + second_term
    return kl

def head_edl_loss(func, y, alpha, epoch_num, num_classes, annealing_step, device, useKL=True):
    y = y.to(device)
    alpha = alpha.to(device)
    S = torch.sum(alpha, dim=1, keepdim=True)
    A = torch.sum(y * (func(S) - func(alpha)), dim=1, keepdim=True)
    if not useKL:
        return A
    annealing_coef = torch.min(torch.tensor(1.0, dtype=torch.float32), torch.tensor(epoch_num / annealing_step, dtype=torch.float32))
    kl_alpha = (alpha - 1) * (1 - y) + 1
    kl_div = annealing_coef * kl_divergence(kl_alpha, num_classes, device=device)
    return A + kl_div

def edl_digamma_loss(alpha, target, epoch_num, num_classes, annealing_step, device):
    loss = head_edl_loss(torch.digamma, target, alpha, epoch_num, num_classes, annealing_step, device)
    return torch.mean(loss)

def get_dc_loss(evidences, device):
    num_views = len(evidences)
    batch_size, num_classes = (evidences[0].shape[0], evidences[0].shape[1])
    p = torch.zeros((num_views, batch_size, num_classes)).to(device)
    u = torch.zeros((num_views, batch_size)).to(device)
    for v in range(num_views):
        alpha = evidences[v] + 1
        S = torch.sum(alpha, dim=1, keepdim=True)
        p[v] = alpha / S
        u[v] = torch.squeeze(num_classes / S)
    dc_sum = 0
    for i in range(num_views):
        pd = torch.sum(torch.abs(p - p[i]) / 2, dim=2) / (num_views - 1)
        cc = (1 - u[i]) * (1 - u)
        dc = pd * cc
        dc_sum = dc_sum + torch.sum(dc, dim=0)
    dc_sum = torch.mean(dc_sum)
    return dc_sum

def get_loss(evidences, evidence_a, target, epoch_num, num_classes, annealing_step, gamma, device):
    target = F.one_hot(target, num_classes)
    alpha_a = evidence_a + 1
    loss_acc = edl_digamma_loss(alpha_a, target, epoch_num, num_classes, annealing_step, device)
    for v in range(len(evidences)):
        alpha = evidences[v] + 1
        loss_acc += edl_digamma_loss(alpha, target, epoch_num, num_classes, annealing_step, device)
    loss_acc = loss_acc / (len(evidences) + 1)
    loss = loss_acc + gamma * get_dc_loss(evidences, device)
    return loss

def load_author_loss():
    return sys.modules[__name__]

class DBFAuthorRecipeHead(HGCNHCMAFHead):

    def __init__(self, feature_width=200, classes=2, learning_rate=0.003, weight_decay=1e-05, annealing_updates=50, conflict_weight=0.5, conflict_power=1):
        super().__init__(feature_width=feature_width, classes=classes, variant='H_DBF')
        if learning_rate <= 0 or weight_decay < 0 or annealing_updates < 1 or (conflict_weight < 0):
            raise ValueError('Invalid author-recipe adaptation parameters')
        self.dbf = DiscountedBeliefFusion(conflict_power)
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.annealing_updates = annealing_updates
        self.conflict_weight = conflict_weight
        self.author_loss = load_author_loss()

    def training_loss(self, out, labels, main_update):
        views = dict(enumerate(out['view_evidence'].unbind(1)))
        return self.author_loss.get_loss(views, out['fused_evidence'], labels, main_update, self.classes, self.annealing_updates, self.conflict_weight, labels.device)

    def make_optimizer(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

class ReadoutVariant(DBFAuthorRecipeHead):

    def __init__(self, feature_width=200, classes=5, independent_evidence=False, regular_dropout=False, conflict_weight=0.5):
        super().__init__(feature_width=feature_width, classes=classes, learning_rate=0.0005, weight_decay=0.0, annealing_updates=50, conflict_weight=conflict_weight)
        self.independent_evidence = independent_evidence
        self.regular_dropout = regular_dropout
        if independent_evidence:
            self.evidence_heads = nn.ModuleList([deepcopy(self.evidence_head) for _ in range(3)])
            del self.evidence_head
        if regular_dropout:
            for branch in [self.read12, self.read3]:
                for i, layer in enumerate(branch):
                    if isinstance(layer, nn.AlphaDropout):
                        branch[i] = nn.Dropout(layer.p)

    def load_reference(self, state):
        mapped = dict(state)
        if self.independent_evidence:
            for part in ['weight', 'bias']:
                value = mapped.pop(f'evidence_head.{part}')
                for view in range(3):
                    mapped[f'evidence_heads.{view}.{part}'] = value
        self.load_state_dict(mapped)

    def forward(self, features):
        features = [h.detach() for h in features]
        joined = torch.cat(features, -1)
        contexts = [a(h, joined) for a, h in zip(self.interaction, features)]
        inter = [self.read12(contexts[0]), self.read12(contexts[1]), self.read3(contexts[2])]
        representation = [0.3 * d(h) + 0.7 * c for d, h, c in zip(self.direct, features, inter)]
        evidence = torch.stack([F.softplus(self.evidence_heads[i](h) if self.independent_evidence else self.evidence_head(h)) for i, h in enumerate(representation)], 1)
        fused = self.dbf(evidence)['evidence']
        alpha = fused + 1
        p = alpha / alpha.sum(-1, keepdim=True)
        return {'logits': p.clamp_min(1e-12).log(), 'prob': p, 'view_evidence': evidence, 'fused_evidence': fused}

class ClassifierInitializedHead(ReadoutVariant):

    def __init__(self, classes=5):
        super().__init__(classes=classes, independent_evidence=True, regular_dropout=False, conflict_weight=0.0)

    @torch.no_grad()
    def transplant(self, auxiliary):
        for direct, evidence, source in zip(self.direct, self.evidence_heads, auxiliary):
            linear = source.clf[0]
            assert isinstance(linear, nn.Linear)
            assert linear.out_features == self.classes
            direct.weight[:self.classes].copy_(linear.weight / 0.3)
            direct.bias[:self.classes].zero_()
            evidence.weight.zero_()
            evidence.weight[:, :self.classes].copy_(torch.eye(self.classes, device=evidence.weight.device))
            evidence.bias.copy_(linear.bias)
        for branch in [self.read12, self.read3]:
            last = [layer for layer in branch if isinstance(layer, nn.Linear)][-1]
            last.weight.zero_()
            last.bias.zero_()

class EvidenceObjectiveHead(ClassifierInitializedHead):

    def __init__(self, objective, classes=5):
        super().__init__(classes=classes)
        assert objective in ['mse', 'logmean']
        self.data_objective = objective

    def training_loss(self, out, labels, main_update):
        y = F.one_hot(labels, self.classes).to(out['view_evidence'].dtype)
        losses = []
        for e in [out['fused_evidence'], *out['view_evidence'].unbind(1)]:
            alpha = e + 1
            strength = alpha.sum(-1, keepdim=True)
            if self.data_objective == 'mse':
                p = alpha / strength
                data_term = ((y - p).square() + p * (1 - p) / (strength + 1)).sum(-1, keepdim=True)
            else:
                data_term = (y * (strength.log() - alpha.log())).sum(-1, keepdim=True)
            wrong_alpha = e * (1 - y) + 1
            kl = self.author_loss.kl_divergence(wrong_alpha, self.classes, labels.device)
            losses.append((data_term + min(1.0, main_update / self.annealing_updates) * kl).mean())
        return sum(losses) / len(losses)

class JointMSEHead(EvidenceObjectiveHead):

    def __init__(self, classes=5):
        super().__init__('mse', classes=classes)

    def forward(self, features):
        joined = torch.cat(features, -1)
        contexts = [a(h, joined) for a, h in zip(self.interaction, features)]
        inter = [self.read12(contexts[0]), self.read12(contexts[1]), self.read3(contexts[2])]
        representations = [0.3 * d(h) + 0.7 * c for d, h, c in zip(self.direct, features, inter)]
        evidence = torch.stack([F.softplus(head(h)) for head, h in zip(self.evidence_heads, representations)], 1)
        fused = self.dbf(evidence)['evidence']
        alpha = fused + 1
        p = alpha / alpha.sum(-1, keepdim=True)
        return {'logits': p.clamp_min(1e-12).log(), 'prob': p, 'view_evidence': evidence, 'fused_evidence': fused}

class AblationHead(JointMSEHead):

    def __init__(self, classes, method):
        super().__init__(classes=classes)
        self.method = method
        if method == 'No_HCMAF':
            for p in self.interaction.parameters():
                p.requires_grad_(False)
        if method == 'No_DBF':
            for p in self.dbf.parameters():
                p.requires_grad_(False)

    def forward(self, features):
        if self.method == 'No_HCMAF':
            contexts = features
        else:
            joined = torch.cat(features, -1)
            contexts = [a(h, joined) for a, h in zip(self.interaction, features)]
        inter = [self.read12(contexts[0]), self.read12(contexts[1]), self.read3(contexts[2])]
        reps = [0.3 * d(h) + 0.7 * c for d, h, c in zip(self.direct, features, inter)]
        evidence = torch.stack([F.softplus(head(h)) for head, h in zip(self.evidence_heads, reps)], 1)
        fused = evidence.mean(1) if self.method == 'No_DBF' else self.dbf(evidence)['evidence']
        alpha = fused + 1
        p = alpha / alpha.sum(-1, keepdim=True)
        return {'logits': p.clamp_min(1e-12).log(), 'prob': p, 'view_evidence': evidence, 'fused_evidence': fused}

class MeanHead(AblationHead):

    def __init__(self, classes, interaction=True, dbf=False):
        super().__init__(classes, 'Full_B' if dbf else 'No_DBF')
        self.use_interaction = interaction
        if not interaction:
            for p in self.interaction.parameters():
                p.requires_grad_(False)

    def forward(self, features):
        if self.use_interaction:
            return super().forward(features)
        inter = [self.read12(features[0]), self.read12(features[1]), self.read3(features[2])]
        reps = [0.3 * d(h) + 0.7 * c for d, h, c in zip(self.direct, features, inter)]
        e = torch.stack([F.softplus(c(h)) for c, h in zip(self.evidence_heads, reps)], 1)
        fused = e.mean(1)
        a = fused + 1
        p = a / a.sum(-1, keepdim=True)
        return {'logits': p.clamp_min(1e-12).log(), 'prob': p, 'view_evidence': e, 'fused_evidence': fused}
