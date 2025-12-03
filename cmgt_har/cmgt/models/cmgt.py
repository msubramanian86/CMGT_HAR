import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import Conv1DEncoder, SkeletonEncoder, AudioEncoder
from ..config import CMGTConfig


class EdgeConditionedMultiHeadAttention(nn.Module):
    """Sparse, edge-conditioned multi-head attention on a graph.

    Nodes are indexed 0..N-1 per sample; edges are given as (src_idx, dst_idx).
    """
    def __init__(self, d_model: int, n_heads: int, d_edge: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.edge_mlp = nn.Sequential(
            nn.Linear(d_edge, self.d_head),
            nn.GELU(),
        )
        self.edge_u = nn.Parameter(torch.randn(self.d_head))
        self.bias_intra = nn.Parameter(torch.zeros(1))
        self.bias_inter = nn.Parameter(torch.zeros(1))

    def forward(self, h, edge_index, edge_attr, edge_type):
        """Graph attention.

        h: (N, d_model)
        edge_index: (2, E)  [src, dst]
        edge_attr: (E, d_edge)
        edge_type: (E,)  0=intra,1=inter
        """
        N = h.size(0)
        E = edge_index.size(1)

        q = self.q_proj(h).view(N, self.n_heads, self.d_head)  # (N, H, Dh)
        k = self.k_proj(h).view(N, self.n_heads, self.d_head)
        v = self.v_proj(h).view(N, self.n_heads, self.d_head)

        src, dst = edge_index  # (E,)
        q_i = q[dst]           # (E, H, Dh)  messages into dst
        k_j = k[src]           # (E, H, Dh)
        v_j = v[src]           # (E, H, Dh)

        edge_feat = self.edge_mlp(edge_attr)  # (E, Dh)
        edge_feat = edge_feat.unsqueeze(1)    # (E, 1, Dh)

        scores = (q_i * k_j).sum(-1) / math.sqrt(self.d_head)  # (E, H)
        # Edge-conditioned term
        scores = scores + (edge_feat * self.edge_u).sum(-1)    # (E, H)

        # Edge type bias
        bias = torch.where(edge_type == 0, self.bias_intra, self.bias_inter)  # (E, 1)
        scores = scores + bias

        # Softmax over incoming edges per dst node, head-wise
        attn = torch.zeros_like(scores)
        for h_idx in range(self.n_heads):
            # segment softmax by dst
            scores_h = scores[:, h_idx]
            max_per_dst = torch.zeros(N, device=h.device).index_put_(
                (dst,), scores_h, accumulate=False
            )
            max_vals = max_per_dst[dst]
            exp_scores = torch.exp(scores_h - max_vals)
            denom_per_dst = torch.zeros(N, device=h.device).index_add_(
                0, dst, exp_scores
            )
            attn[:, h_idx] = exp_scores / (denom_per_dst[dst] + 1e-8)

        # Aggregate messages
        z = torch.zeros_like(q)
        for h_idx in range(self.n_heads):
            msg = v_j[:, h_idx, :] * attn[:, h_idx].unsqueeze(-1)  # (E, Dh)
            z_h = torch.zeros(N, self.d_head, device=h.device)
            z_h.index_add_(0, dst, msg)
            z[:, h_idx, :] = z_h

        z = z.view(N, self.d_model)
        out = self.out_proj(z)
        return out, attn


class CMGTLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_edge: int, dropout: float):
        super().__init__()
        self.attn = EdgeConditionedMultiHeadAttention(d_model, n_heads, d_edge)
        self.ln1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_attr, edge_type):
        attn_out, _ = self.attn(h, edge_index, edge_attr, edge_type)
        h = self.ln1(h + self.dropout(attn_out))
        ff_out = self.ff(h)
        h = self.ln2(h + self.dropout(ff_out))
        return h


class CMGTModel(nn.Module):
    """Cross-Modal Graph Transformer for window-level HAR.

    This implementation mirrors the paper at a high level but avoids
    dataset-specific preprocessing. You are expected to adapt the
    modality inputs to your own pipelines.
    """
    def __init__(
        self,
        config: CMGTConfig,
        mod_channels: Dict[str, int],
        edge_feat_dim: int = 4,
    ):
        super().__init__()
        self.cfg = config
        self.mod_channels = mod_channels
        d_model = config.d_model

        # Encoders per modality
        self.encoders = nn.ModuleDict()
        for mod, c_in in mod_channels.items():
            if mod.lower() in ["imu", "physio", "ecg", "eda"]:
                self.encoders[mod] = Conv1DEncoder(c_in, d_model)
            elif mod.lower() in ["skel", "skeleton"]:
                self.encoders[mod] = SkeletonEncoder(c_in, d_model)
            elif mod.lower() in ["aud", "audio"]:
                self.encoders[mod] = AudioEncoder(1, d_model)
            else:
                self.encoders[mod] = Conv1DEncoder(c_in, d_model)

        # Modality, channel, patch embeddings are approximated
        self.mod_embed = nn.Embedding(len(mod_channels), d_model)

        self.layers = nn.ModuleList(
            [CMGTLayer(d_model, config.n_heads, edge_feat_dim, config.dropout)
             for _ in range(config.n_layers)]
        )

        # Modality gate
        self.mod_gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, len(mod_channels)),
        )

        # Readout
        self.readout_W = nn.Linear(d_model, d_model)
        self.readout_a = nn.Parameter(torch.randn(d_model))

        # Classifier
        self.fc = nn.Linear(d_model, config.num_classes)
        self.T_cal = nn.Parameter(torch.tensor(1.0))

    def build_graph(
        self,
        tokens: torch.Tensor,
        mod_ids: torch.Tensor,
        k_intra: int,
        k_inter: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Naive correlation-based graph builder.

        tokens: (N, d)
        mod_ids: (N,) in {0..M-1}
        Returns edge_index (2,E), edge_attr (E,4), edge_type (E,)
        """
        N, d = tokens.shape
        # Simple cosine similarity as proxy for correlation
        norm_t = F.normalize(tokens, dim=-1)
        sim = norm_t @ norm_t.t()  # (N, N)
        idx = torch.arange(N, device=tokens.device)

        edges_src = []
        edges_dst = []
        edge_feats = []
        edge_types = []

        for i in range(N):
            same = (mod_ids == mod_ids[i])
            diff = ~same

            sim_i = sim[i]

            # Intra
            intra_idx = torch.where(same)[0]
            intra_sim = sim_i[intra_idx]
            topk_intra = torch.topk(intra_sim, min(k_intra+1, intra_sim.numel())).indices
            for j_idx in topk_intra:
                j = intra_idx[j_idx].item()
                if j == i:
                    continue
                edges_src.append(j)
                edges_dst.append(i)
                edge_feats.append([float(sim[i, j]), 0.0, 1.0 if i == j else 0.0, abs(i-j)])
                edge_types.append(0)

            # Inter
            inter_idx = torch.where(diff)[0]
            if inter_idx.numel() > 0 and k_inter > 0:
                inter_sim = sim_i[inter_idx]
                topk_inter = torch.topk(inter_sim, min(k_inter, inter_sim.numel())).indices
                for j_idx in topk_inter:
                    j = inter_idx[j_idx].item()
                    edges_src.append(j)
                    edges_dst.append(i)
                    # Placeholder lag feature (0.0); you can extend with real lag estimation
                    edge_feats.append([float(sim[i, j]), 0.0, 0.0, abs(i-j)])
                    edge_types.append(1)

        edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long, device=tokens.device)
        edge_attr = torch.tensor(edge_feats, dtype=torch.float32, device=tokens.device)
        edge_type = torch.tensor(edge_types, dtype=torch.long, device=tokens.device)
        return edge_index, edge_attr, edge_type

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward on a batch.

        batch: dict mapping modality name to tensor of shape (B, T, C) or
               for audio (B, F, T_f).
        Returns logits of shape (B, num_classes).
        """
        device = next(self.parameters()).device
        tokens_list = []
        mod_ids_list = []
        batch_ids_list = []

        mod_to_id = {m: i for i, m in enumerate(self.mod_channels.keys())}

        # Encode each modality, flatten tokens per batch
        for m, x in batch.items():
            if m not in self.encoders:
                continue
            enc = self.encoders[m]
            x = x.to(device)
            z = enc(x)  # (B, T, d)
            B, T, D = z.shape
            tokens_list.append(z.reshape(B*T, D))
            mod_ids_list.append(torch.full((B*T,), mod_to_id[m], device=device, dtype=torch.long))
            # batch index
            b_ids = torch.arange(B, device=device).unsqueeze(1).repeat(1, T).reshape(-1)
            batch_ids_list.append(b_ids)

        tokens = torch.cat(tokens_list, dim=0)      # (N_total, d)
        mod_ids = torch.cat(mod_ids_list, dim=0)    # (N_total,)
        batch_ids = torch.cat(batch_ids_list, dim=0)# (N_total,)
        N_total = tokens.size(0)

        # Modality embedding
        tokens = tokens + self.mod_embed(mod_ids)

        # Build graph *per batch*; for simplicity, build one large graph
        edge_index, edge_attr, edge_type = self.build_graph(
            tokens, mod_ids,
            self.cfg.k_intra, self.cfg.k_inter
        )

        h = tokens
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr, edge_type)

        # Modality reliability gate (global)
        # Pool over nodes per batch, then project
        B = batch_ids.max().item() + 1
        pooled = torch.zeros(B, h.size(1), device=device)
        pooled.scatter_add_(0, batch_ids.unsqueeze(-1).expand_as(h), h)
        counts = torch.bincount(batch_ids, minlength=B).clamp_min(1).unsqueeze(-1)
        pooled = pooled / counts
        gate_logits = self.mod_gate(pooled)  # (B, M)
        gate = torch.sigmoid(gate_logits)    # (B, M)

        # Attention-based readout per batch
        wh = torch.tanh(self.readout_W(h))  # (N_total, d)
        attn_scores = (wh * self.readout_a).sum(-1)  # (N_total,)
        # Normalize per batch
        max_per_batch = torch.zeros(B, device=device).index_put_(
            (batch_ids,), attn_scores, accumulate=False
        )
        attn_exp = torch.exp(attn_scores - max_per_batch[batch_ids])
        denom = torch.zeros(B, device=device).index_add_(0, batch_ids, attn_exp)
        alpha = attn_exp / (denom[batch_ids] + 1e-8)

        # Apply modality gate
        gate_per_node = gate[batch_ids, mod_ids]
        alpha = alpha * gate_per_node
        # Renormalize per batch
        denom2 = torch.zeros(B, device=device).index_add_(0, batch_ids, alpha)
        alpha = alpha / (denom2[batch_ids] + 1e-8)

        # Weighted sum to get g_w per batch
        g = torch.zeros(B, h.size(1), device=device)
        g.scatter_add_(0, batch_ids.unsqueeze(-1).expand_as(h), h * alpha.unsqueeze(-1))

        logits = self.fc(g)
        return logits

    def predict_proba(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        logits = self.forward(batch)
        return F.softmax(logits / self.T_cal.clamp(min=1e-3), dim=-1)
