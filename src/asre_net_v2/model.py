"""ASRE-Net V2 - Adaptive Spectral-Relational Evolution Network (convolution-free, trained from scratch).

This module is extracted verbatim from the notebooks used for all experiments in the paper
(notebooks/ASRE_Net_V2_Part*.ipynb); only the imports and this header were added.
Components: AdaptiveFrequencyEncoder (AFBL), CrossScaleRelationalEvolution (CSRE),
ClassConditionedRelationalGate (CCRO), HierarchicalFusion, ASRENetV2, asre_v2_loss.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class Cfg:
    # data
    image_size: int = 128
    val_fraction: float = 0.15
    group_split: bool = True        # duplicate-aware train/val split (exact copies never straddle the split; near-copies dropped from val)
    near_corr: float = 0.99         # images with Pearson r >= near_corr (32x32 gray) are kept together on one side of the train/val split
    num_workers: int = 2
    # model
    embedding_dim: int = 96
    scales: tuple = (4, 8, 16)
    top_k: int = 10
    evolution_steps: int = 2
    dropout: float = 0.20
    # training
    epochs: int = 100
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 2.0
    amp: bool = False            # DCT/quantile ops: keep fp32 by default for stability
    patience: int = 0            # 0 = no early stopping (matches original train.py)
    # loss weights
    w_aux: float = 0.15
    w_proto: float = 0.10
    w_evolution: float = 0.01
    w_frequency: float = 0.01
    w_separation: float = 0.05
    # ablation switches (all True = full ASRE-Net V2)
    use_afbl: bool = True          # False -> fixed (non-learnable) frequency band centers/temperature
    use_cross_scale: bool = True   # False -> no parent-child links
    use_evolution: bool = True     # False -> fixed graph (adjacency from initial scores only)
    use_ccro: bool = True          # False -> no class-conditioned gate
    seed: int = 42

CFG = Cfg()


def dct_matrix(n, device=None, dtype=torch.float32):
    """Orthonormal DCT-II basis matrix."""
    x = torch.arange(n, device=device, dtype=dtype)
    u = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)
    mat = torch.cos(math.pi * (2 * x + 1) * u / (2 * n))
    mat[0] *= math.sqrt(1.0 / n)
    if n > 1: mat[1:] *= math.sqrt(2.0 / n)
    return mat


class AdaptiveFrequencyEncoder(nn.Module):
    """DCT region descriptors with learnable frequency-band centers (AFBL). No convolutions.
    learnable=False freezes band centers/temperature (ablation)."""
    def __init__(self, embedding_dim=96, scales=(4, 8, 16), learnable=True):
        super().__init__()
        self.scales = tuple(scales)
        self.register_buffer("band_centers_raw", torch.tensor([-1.25, 0.0, 1.25]))
        if learnable:
            self.band_centers_delta = nn.Parameter(torch.zeros(3))
            self.log_band_temperature = nn.Parameter(torch.tensor(-2.0))
        else:
            self.register_buffer("band_centers_delta", torch.zeros(3))
            self.register_buffer("log_band_temperature", torch.tensor(-2.0))
        # 3 band energies + 9 stats (mean,var,std,skew,kurt,entropy-proxy,p95-p05,gx,gy) + 4 coords = 16
        self.project = nn.Sequential(
            nn.Linear(16, 128), nn.GELU(), nn.LayerNorm(128),
            nn.Linear(128, embedding_dim), nn.LayerNorm(embedding_dim))
        self.scale_embedding = nn.Embedding(len(self.scales), embedding_dim)

    def _frequency_membership(self, P, device, dtype):
        u = torch.arange(P, device=device, dtype=dtype)
        uu, vv = torch.meshgrid(u, u, indexing="ij")
        radius = torch.sqrt(uu.square() + vv.square()) / (math.sqrt(2.0) * max(P - 1, 1))
        centers = torch.sigmoid(self.band_centers_raw.to(dtype) + self.band_centers_delta)
        temp = F.softplus(self.log_band_temperature) + 0.025
        logits = -((radius[..., None] - centers) ** 2) / temp
        return torch.softmax(logits, dim=-1)

    def _patch_descriptors(self, patches, scale_idx, coords):
        B, N, P, _ = patches.shape
        C = dct_matrix(P, patches.device, patches.dtype)
        coeff = torch.matmul(torch.matmul(C, patches), C.T)
        energy = coeff.square()
        membership = self._frequency_membership(P, patches.device, patches.dtype)
        band_energy = torch.log1p(torch.einsum("bnij,ijk->bnk", energy, membership) / (P * P))

        mean = patches.mean(dim=(-1, -2))
        centered = patches - mean[..., None, None]
        var = centered.square().mean(dim=(-1, -2))
        std = torch.sqrt(var + 1e-6)
        skew = centered.pow(3).mean(dim=(-1, -2)) / (std.pow(3) + 1e-6)
        kurt = centered.pow(4).mean(dim=(-1, -2)) / (var.square() + 1e-6)
        entropy_proxy = torch.log(var + 1e-6)
        flat = patches.flatten(-2)
        p05 = torch.quantile(flat, 0.05, dim=-1)
        p95 = torch.quantile(flat, 0.95, dim=-1)
        gx = (patches[..., :, 1:] - patches[..., :, :-1]).abs().mean(dim=(-1, -2))
        gy = (patches[..., 1:, :] - patches[..., :-1, :]).abs().mean(dim=(-1, -2))
        stats = torch.stack([mean, var, std, skew, kurt, entropy_proxy, p95 - p05, gx, gy], dim=-1)
        z = self.project(torch.cat([band_energy, stats, coords], dim=-1))
        return z + self.scale_embedding.weight[scale_idx].view(1, 1, -1)

    def forward(self, images):
        B, C, H, W = images.shape
        if C != 1: raise ValueError("ASRE-Net V2 expects one-channel grayscale input.")
        all_z, all_coords, all_scale = [], [], []
        for si, s in enumerate(self.scales):
            if H % s or W % s: raise ValueError(f"{H}x{W} not divisible by scale {s}")
            ph, pw = H // s, W // s
            patches = images.reshape(B, 1, s, ph, s, pw).permute(0, 2, 4, 1, 3, 5).squeeze(3)
            patches = patches.reshape(B, s * s, ph, pw)
            coords = torch.tensor([[(r + .5) / s, (c + .5) / s, 1. / s, 1. / s]
                                   for r in range(s) for c in range(s)],
                                  device=images.device, dtype=images.dtype)
            coords = coords.unsqueeze(0).expand(B, -1, -1)
            all_z.append(self._patch_descriptors(patches, si, coords))
            all_coords.append(coords); all_scale.extend([si] * (s * s))
        return (torch.cat(all_z, 1), torch.cat(all_coords, 1),
                torch.tensor(all_scale, device=images.device, dtype=torch.long))

    def frequency_center_regularizer(self):
        centers = torch.sigmoid(self.band_centers_raw + self.band_centers_delta)
        return F.relu(0.08 - (centers[1:] - centers[:-1])).square().mean()


class CrossScaleRelationalEvolution(nn.Module):
    """Sparse relational evolution: similarity + spatial proximity + parent-child links.
    use_cross_scale=False removes parent-child bias; use_evolution=False keeps the initial graph fixed."""
    def __init__(self, dim=96, scales=(4, 8, 16), top_k=10, steps=2,
                 use_cross_scale=True, use_evolution=True):
        super().__init__()
        self.scales, self.top_k, self.steps = tuple(scales), top_k, steps
        self.use_cross_scale, self.use_evolution = use_cross_scale, use_evolution
        self.feature_map = nn.Linear(dim, dim, bias=False)
        self.update_query = nn.Linear(dim, dim, bias=False)
        self.update_key = nn.Linear(dim, dim, bias=False)
        self.edge_bias = nn.Parameter(torch.tensor(0.0))
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(0.5))
        self.cross_scale_bias = nn.Parameter(torch.tensor(0.5))
        self.rho_raw = nn.Parameter(torch.tensor(0.0))
        self.norm = nn.LayerNorm(dim)

    def _parent_child_mask(self, coords, scale_ids):
        B, N, _ = coords.shape
        centers, sizes = coords[..., :2], coords[..., 2:4].mean(dim=-1)
        dist = torch.cdist(centers, centers)
        different = scale_ids.view(1, N, 1) != scale_ids.view(1, 1, N)
        radius = (sizes.unsqueeze(1) + sizes.unsqueeze(2)) * 0.55
        return (different & (dist <= radius)).expand(B, -1, -1)

    def _scores(self, z, coords, scale_ids):
        zn = F.normalize(z, dim=-1)
        sim = torch.bmm(zn, zn.transpose(1, 2))
        dist = torch.cdist(coords[..., :2], coords[..., :2])
        score = self.alpha * sim - self.beta.abs() * dist
        if self.use_cross_scale:
            pc = self._parent_child_mask(coords, scale_ids)
            score = score + self.cross_scale_bias * pc.to(score.dtype)
        eye = torch.eye(score.shape[-1], device=score.device, dtype=torch.bool)
        return score.masked_fill(eye.unsqueeze(0), -1e4)

    def _topk_adjacency(self, scores):
        k = min(self.top_k, scores.shape[-1] - 1)
        values, indices = torch.topk(scores, k=k, dim=-1)
        sparse = torch.full_like(scores, -1e4); sparse.scatter_(-1, indices, values)
        return torch.softmax(sparse, dim=-1)

    def forward(self, z, coords, scale_ids):
        adjacency = self._topk_adjacency(self._scores(z, coords, scale_ids))
        reg = z.new_zeros(())
        for _ in range(self.steps):
            z_next = self.norm(z + F.gelu(torch.bmm(adjacency, self.feature_map(z))))
            if self.use_evolution:
                q, k = self.update_query(z_next), self.update_key(z_next)
                edge_logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(z.shape[-1])
                delta = torch.sigmoid(edge_logits + self.edge_bias + adjacency)
                target = self._topk_adjacency(self._scores(z_next, coords, scale_ids))
                rho = torch.sigmoid(self.rho_raw)
                evolved = (1 - rho) * adjacency + rho * (delta * target)
                evolved = evolved / evolved.sum(-1, keepdim=True).clamp_min(1e-8)
                reg = reg + (evolved - adjacency).square().mean()
                adjacency = evolved
            z = z_next
        return z, adjacency, reg


class ClassConditionedRelationalGate(nn.Module):
    """CCRO: provisional class probabilities (no ground-truth labels at inference) gate features."""
    def __init__(self, dim=96, num_classes=4, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.prototypes = nn.Parameter(torch.randn(num_classes, dim) * 0.02)
        self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim), nn.Sigmoid())
        self.temperature_raw = nn.Parameter(torch.tensor(0.0))
        self.norm = nn.LayerNorm(dim)

    def forward(self, z):
        global_repr = z.mean(dim=1)
        temp = F.softplus(self.temperature_raw) + 0.05
        logits = -torch.cdist(global_repr, self.prototypes, p=2).square() / temp
        probs = torch.softmax(logits, dim=-1)
        if not self.enabled:           # ablation: skip gating, keep aux head for logging only
            return z, logits, probs
        context = (probs @ self.prototypes).unsqueeze(1).expand_as(z)
        gate = self.gate(torch.cat([z, context], dim=-1))
        return self.norm(z + gate * context), logits, probs


class HierarchicalFusion(nn.Module):
    def __init__(self, dim=96, num_scales=3):
        super().__init__()
        self.num_scales = num_scales
        self.scale_score = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))
        self.scale_bias = nn.Parameter(torch.zeros(num_scales))
        self.norm = nn.LayerNorm(dim)

    def forward(self, z, scale_ids):
        pooled = torch.stack([z[:, scale_ids == s].mean(dim=1) for s in range(self.num_scales)], dim=1)
        w = torch.softmax(self.scale_score(pooled).squeeze(-1) + self.scale_bias, dim=1)
        return self.norm((pooled * w.unsqueeze(-1)).sum(dim=1)), w


class ASRENetV2(nn.Module):
    def __init__(self, num_classes=4, cfg=CFG):
        super().__init__()
        d = cfg.embedding_dim
        self.encoder = AdaptiveFrequencyEncoder(d, cfg.scales, learnable=cfg.use_afbl)
        self.evolution = CrossScaleRelationalEvolution(d, cfg.scales, cfg.top_k, cfg.evolution_steps,
                                                       cfg.use_cross_scale, cfg.use_evolution)
        self.class_gate = ClassConditionedRelationalGate(d, num_classes, enabled=cfg.use_ccro)
        self.fusion = HierarchicalFusion(d, len(cfg.scales))
        self.classifier = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(cfg.dropout),
                                        nn.Linear(d, num_classes))
        self.final_prototypes = nn.Parameter(torch.randn(num_classes, d) * 0.02)
        self.proto_temperature_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, images):
        z, coords, scale_ids = self.encoder(images)
        z, adjacency, evo_reg = self.evolution(z, coords, scale_ids)
        z, prov_logits, prov_probs = self.class_gate(z)
        fused, scale_w = self.fusion(z, scale_ids)
        logits_dense = self.classifier(fused)
        temp = F.softplus(self.proto_temperature_raw) + 0.05
        logits_proto = -torch.cdist(fused, self.final_prototypes, p=2).square() / temp
        return {"logits": 0.5 * logits_dense + 0.5 * logits_proto,
                "dense_logits": logits_dense, "prototype_logits": logits_proto,
                "provisional_logits": prov_logits, "provisional_probs": prov_probs,
                "features": fused, "adjacency": adjacency, "scale_weights": scale_w,
                "evolution_reg": evo_reg,
                "frequency_reg": self.encoder.frequency_center_regularizer()}


def asre_v2_loss(out, labels, model, cfg=CFG, margin=2.0):
    ce = F.cross_entropy(out["logits"], labels)
    aux = F.cross_entropy(out["provisional_logits"], labels)
    d = torch.cdist(out["features"], model.final_prototypes, p=2).square()
    compact = d[torch.arange(labels.shape[0], device=labels.device), labels].mean()
    pd = torch.cdist(model.final_prototypes, model.final_prototypes)
    eye = torch.eye(pd.shape[0], device=pd.device, dtype=torch.bool)
    sep = F.relu(margin - pd[~eye]).square().mean()
    total = (ce + cfg.w_aux * aux + cfg.w_proto * compact + cfg.w_evolution * out["evolution_reg"]
             + cfg.w_frequency * out["frequency_reg"] + cfg.w_separation * sep)
    parts = {k: float(v.detach()) for k, v in
             dict(ce=ce, aux=aux, compact=compact, evolution=out["evolution_reg"],
                  frequency=out["frequency_reg"], separation=sep).items()}
    return total, parts
