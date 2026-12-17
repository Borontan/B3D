"""
PlaneAwareEncoder: 平面感知的建筑点云编码器
===============================================

将 PaCo 的 plane proxy 思想融入 PolyBuilding 的 Perceiver 编码器。
复用 Michelangelo 已有的 FourierEmbedder、ResidualCrossAttentionBlock 和 Transformer。

原始架构 (Michelangelo CrossAttentionEncoder):
    点云 (N,3) + normals (N,3) -> FourierPE + Linear -> (N,d)
        -> CrossAttention(Q=learnable_queries, KV=point_features) -> (L,d)
        -> SelfAttention x 8 -> (L,d)  shape latent tokens

改进架构 (PlaneAwareCrossAttentionEncoder):
    点云 (N,3) + normals (N,3) -> FourierPE + Linear -> F_point (N,d)   [不变]
        -> SoftPlaneGrouping -> F_plane (K,d)                            [新增]
        -> PlanePointBidirectionalAttention x R 轮                       [新增]
        -> Concat(F_point', F_plane') -> (N+K, d)                       [新增]
        -> CrossAttention(Q=learnable_queries, KV=concat) -> (L,d)      [修改KV来源]
        -> SelfAttention x 8 -> (L,d)  shape latent tokens              [不变]

关键设计原则:
    1. 输出维度与原始编码器完全一致 -> OPT-350m 解码器无需任何修改
    2. 新增模块全部可微 -> 支持端到端训练
    3. 与 CrossAttentionEncoder 接口一致, 可直接替换
    4. 原始 Perceiver 的权重可从预训练 checkpoint 加载
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from einops import repeat

from polybuilding.miche.michelangelo.models.modules.embedder import FourierEmbedder
from polybuilding.miche.michelangelo.models.modules.transformer_blocks import (
    ResidualCrossAttentionBlock,
    Transformer,
)
from polybuilding.miche.michelangelo.models.modules.checkpoint import checkpoint


# ============================================================
# 1. 核心新增模块: Soft Plane Grouping
# ============================================================

class PlanePriorQueries(nn.Module):
    """Initialize observed and hypothesized queries from the current point features."""

    def __init__(self, width):
        super().__init__()
        self.observed = nn.Sequential(
            nn.Linear(width + 8, width), nn.GELU(), nn.Linear(width, width), nn.LayerNorm(width),
        )
        self.global_feature = nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width), nn.LayerNorm(width),
        )
        self.seed_update = nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width),
        )
        self.seed_norm = nn.LayerNorm(width)

    def forward(self, points, seeds, prior):
        slots = torch.arange(seeds.shape[1], device=points.device)
        membership = prior["point_ids"].unsqueeze(-1) == slots
        counts = membership.sum(dim=1).clamp_min(1).unsqueeze(-1)
        means = torch.bmm(membership.transpose(1, 2).to(points.dtype), points) / counts
        geometry = prior["geometry"].to(means.dtype)
        observed_queries = self.observed(torch.cat([geometry, means], dim=-1))

        global_feature = self.global_feature(torch.cat([points.mean(dim=1), points.amax(dim=1)], dim=-1))
        context = global_feature.unsqueeze(1).expand_as(seeds)
        residual = self.seed_update(torch.cat([seeds, context], dim=-1))
        hypotheses = self.seed_norm(seeds + residual)
        return torch.where(prior["observed"].unsqueeze(-1), observed_queries, hypotheses)


class SoftPlaneGrouping(nn.Module):
    """可微分的软平面分组模块.

    借鉴 PaCo 的 plane proxy 思想, 但用 soft attention 替代
    显式的分割查找表, 实现端到端可微.

    原理:
        1. K 个可学习的 plane queries 作为"平面模板"
        2. 每个点和每个模板计算相似度 -> softmax -> soft assignment
        3. 按 assignment 加权聚合点特征 -> plane proxy 特征
    """

    def __init__(self, embed_dim=768, num_plane_queries=40, use_plane_priors=False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_plane_queries = num_plane_queries
        self.scale = embed_dim ** -0.5

        self.plane_queries = nn.Parameter(
            torch.randn(num_plane_queries, embed_dim) * 0.02
        )
        self.point_proj = nn.Linear(embed_dim, embed_dim)
        self.query_proj = nn.Linear(embed_dim, embed_dim)
        self.prior_queries = PlanePriorQueries(embed_dim) if use_plane_priors else None

    def forward(self, F_point, plane_prior=None):
        """
        Args:
            F_point: (B, N, d) -- 点级特征

        Returns:
            F_plane: (B, K, d) -- plane proxy 特征
            A: (B, N, K) -- soft assignment 矩阵
        """
        B = F_point.shape[0]

        point_feat = self.point_proj(F_point)
        queries = self.plane_queries.unsqueeze(0).expand(B, -1, -1)
        if self.prior_queries is not None:
            if plane_prior is None:
                raise ValueError("Plane prior grouping requires a plane_prior batch")
            queries = self.prior_queries(F_point, queries, plane_prior)
        query_feat = self.query_proj(queries)

        scores = torch.bmm(point_feat, query_feat.transpose(1, 2)) * self.scale
        A = torch.softmax(scores, dim=-1)
        F_plane = torch.bmm(A.transpose(1, 2), F_point)
        if self.prior_queries is not None:
            mass = A.sum(dim=1, dtype=torch.float32).unsqueeze(-1)
            F_plane = (F_plane / (mass + 1e-6)).to(F_plane.dtype)
        elif getattr(self, 'normalize_by_mass', False):
            F_plane = F_plane / A.sum(dim=1).unsqueeze(-1).clamp_min(1e-6)

        return F_plane, A


# ============================================================
# 1.b 消融模块: Hard Plane Grouping (PaCo 风格)
# ============================================================

class PlanePointBidirectionalAttention(nn.Module):
    """平面-点双向注意力交互模块.

    使用 Michelangelo 的 ResidualCrossAttentionBlock 实现双向交互:
    - Plane->Point: 点从平面获取全局结构信息
    - Point->Plane: 平面从增强后的点更新自身特征
    """

    def __init__(self, *,
                 device: Optional[torch.device],
                 dtype: Optional[torch.dtype],
                 width: int,
                 heads: int,
                 init_scale: float = 0.25,
                 qkv_bias: bool = True,
                 flash: bool = False):
        super().__init__()

        # Plane -> Point: queries=点, kv=平面
        self.plane_to_point_attn = ResidualCrossAttentionBlock(
            device=device, dtype=dtype,
            width=width, heads=heads,
            init_scale=init_scale, qkv_bias=qkv_bias, flash=flash,
        )

        # Point -> Plane: queries=平面, kv=点
        self.point_to_plane_attn = ResidualCrossAttentionBlock(
            device=device, dtype=dtype,
            width=width, heads=heads,
            init_scale=init_scale, qkv_bias=qkv_bias, flash=flash,
        )

        # Retain these parameters for existing Calgary checkpoints.
        self.reassign_point_proj = nn.Linear(width, width, device=device, dtype=dtype)
        self.reassign_plane_proj = nn.Linear(width, width, device=device, dtype=dtype)

    def forward(self, F_point, F_plane):
        F_point = self.plane_to_point_attn(F_point, F_plane)
        F_plane = self.point_to_plane_attn(F_plane, F_point)
        return F_point, F_plane


class PlaneAwareCrossAttentionEncoder(nn.Module):
    """平面感知的 Perceiver 编码器.

    与 Michelangelo 的 CrossAttentionEncoder 接口完全一致:
    - 输入: pc [B, N, 3], feats [B, N, C]
    - 输出: (latents [B, L, d], pc [B, N, 3])

    可直接替换 shape_model.encoder, 无需修改上下游代码.
    """

    def __init__(self, *,
                 device: Optional[torch.device],
                 dtype: Optional[torch.dtype],
                 num_latents: int,
                 fourier_embedder: FourierEmbedder,
                 point_feats: int,
                 width: int,
                 heads: int,
                 layers: int,
                 init_scale: float = 0.25,
                 qkv_bias: bool = True,
                 flash: bool = False,
                 use_ln_post: bool = False,
                 use_checkpoint: bool = False,
                 # 新增参数
                 num_plane_queries: int = 40,
                 num_bidi_rounds: int = 2):

        super().__init__()

        self.use_checkpoint = use_checkpoint
        self.num_latents = num_latents
        self.num_plane_queries = num_plane_queries
        if num_plane_queries <= 0:
            raise ValueError("Plane priors require num_plane_queries > 0")

        # === 第一层: Point-Level Encoding (复用 Michelangelo) ===
        self.fourier_embedder = fourier_embedder
        self.input_proj = nn.Linear(
            self.fourier_embedder.out_dim + point_feats, width,
            device=device, dtype=dtype,
        )

        self.plane_grouping = SoftPlaneGrouping(width, num_plane_queries, use_plane_priors=True)
        self.bidi_rounds = nn.ModuleList([
            PlanePointBidirectionalAttention(
                device=device, dtype=dtype, width=width, heads=heads,
                init_scale=init_scale, qkv_bias=qkv_bias, flash=flash,
            )
            for _ in range(num_bidi_rounds)
        ])

        # === 第四层: Perceiver Cross-Attention (复用 Michelangelo) ===
        self.query = nn.Parameter(
            torch.randn((num_latents, width), device=device, dtype=dtype) * 0.02
        )
        self.cross_attn = ResidualCrossAttentionBlock(
            device=device, dtype=dtype,
            width=width, heads=heads,
            init_scale=init_scale, qkv_bias=qkv_bias, flash=flash,
        )

        # === Self-Attention (复用 Michelangelo 的 Transformer) ===
        self.self_attn = Transformer(
            device=device, dtype=dtype,
            n_ctx=num_latents, width=width,
            layers=layers, heads=heads,
            init_scale=init_scale, qkv_bias=qkv_bias, flash=flash,
            use_checkpoint=False,
        )

        if use_ln_post:
            self.ln_post = nn.LayerNorm(width, dtype=dtype, device=device)
        else:
            self.ln_post = None

    def _forward(self, pc, feats, plane_prior):
        data = self.fourier_embedder(pc)
        if feats is not None:
            data = torch.cat([data, feats], dim=-1)
        point_features = self.input_proj(data)
        plane_features, _ = self.plane_grouping(point_features, plane_prior)
        for bidi_round in self.bidi_rounds:
            point_features, plane_features = bidi_round(point_features, plane_features)
        kv_features = torch.cat([point_features, plane_features], dim=1)

        query = repeat(self.query, "m c -> b m c", b=pc.shape[0])
        latents = self.self_attn(self.cross_attn(query, kv_features))
        if self.ln_post is not None:
            latents = self.ln_post(latents)
        return latents, pc

    def forward(self, pc, feats, *, plane_prior):
        trainable_params = [parameter for parameter in self.parameters() if parameter.requires_grad]

        def run(pc_, feats_):
            return self._forward(pc_, feats_, plane_prior)

        return checkpoint(run, (pc, feats), trainable_params, self.use_checkpoint)

    def load_pretrained_weights(self, original_encoder):
        """从 Michelangelo 的 CrossAttentionEncoder 加载共享层的预训练权重.

        加载: input_proj, query, cross_attn, self_attn, ln_post
        跳过: plane_grouping, bidi_rounds (随机初始化)
        """
        self.input_proj.load_state_dict(original_encoder.input_proj.state_dict())
        self.query.data.copy_(original_encoder.query.data)
        self.cross_attn.load_state_dict(original_encoder.cross_attn.state_dict())
        self.self_attn.load_state_dict(original_encoder.self_attn.state_dict())

        if self.ln_post is not None and original_encoder.ln_post is not None:
            self.ln_post.load_state_dict(original_encoder.ln_post.state_dict())

        print("[PlaneAwareCrossAttentionEncoder] pretrained weights loaded:")
        print("  loaded:  input_proj, query, cross_attn, self_attn, ln_post")
        print("  random:  plane_grouping, bidi_rounds")
