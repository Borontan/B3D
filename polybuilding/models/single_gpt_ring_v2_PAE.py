"""Plane-aware point encoder for the PolyAnything polygon generator."""

import math
import torch

from polybuilding.models.single_gpt_ring_v2 import SingleGPT
from polybuilding.models.PlaneAwareEncoder import PlaneAwareCrossAttentionEncoder


class SingleGPT_PAE(SingleGPT):
    """SingleGPT with PlaneAwareCrossAttentionEncoder.

    替换 Michelangelo 的 CrossAttentionEncoder, 在 Perceiver 之前插入
    平面感知的层级特征聚合模块 (SoftPlaneGrouping + BidirectionalAttention).

    输出维度不变 (B, 257, 768), 下游 OPT 解码器无需修改.
    """

    def __init__(self, args):
        # 先调用父类, 加载原始 Michelangelo 编码器
        super().__init__(args)

        self._defrozen_encoder = getattr(args, 'defrozen', False)

        # --- 从原始编码器中提取配置 ---
        shape_model = self.point_encoder.model.shape_model
        original_encoder = shape_model.encoder
        width = shape_model.width  # 768
        init_scale = 0.25 * math.sqrt(1.0 / width)

        num_latents = original_encoder.num_latents  # 257
        heads = original_encoder.self_attn.resblocks[0].attn.attention.heads  # 12
        layers = original_encoder.self_attn.layers  # 8
        qkv_bias = original_encoder.cross_attn.attn.c_q.bias is not None  # False
        use_ln_post = original_encoder.ln_post is not None  # True
        point_feats = (
            original_encoder.input_proj.in_features
            - shape_model.fourier_embedder.out_dim
        )  # 3

        num_plane_queries = getattr(args, 'num_plane_queries', 40)
        num_bidi_rounds = getattr(args, 'num_bidi_rounds', 2)
        # --- 创建 PlaneAwareCrossAttentionEncoder ---
        plane_aware_encoder = PlaneAwareCrossAttentionEncoder(
            device=None,
            dtype=None,
            num_latents=num_latents,
            fourier_embedder=shape_model.fourier_embedder,
            point_feats=point_feats,
            width=width,
            heads=heads,
            layers=layers,
            init_scale=init_scale,
            qkv_bias=qkv_bias,
            flash=False,
            use_ln_post=use_ln_post,
            use_checkpoint=original_encoder.use_checkpoint,
            num_plane_queries=num_plane_queries,
            num_bidi_rounds=num_bidi_rounds,
        )

        # --- 从原始编码器加载共享层的预训练权重 ---
        plane_aware_encoder.load_pretrained_weights(original_encoder)

        # --- 替换编码器 (encode_latents / to_shape_latents 自动生效) ---
        shape_model.encoder = plane_aware_encoder

        self._pae_initialized = True
        self.train()

    def encode_condition(self, data_dict):
        surface = data_dict["pc_normal"]
        encoder = self.point_encoder.model.shape_model.encoder
        features, _ = encoder(
            surface[..., :3], surface[..., 3:], plane_prior=data_dict["plane_prior"],
        )
        return features

    def process_point_feature(self, point_feature):
        """Override: detach input to to_shape_latents.

        shape_model.decode() 内的 decoder Transformer 使用 use_checkpoint=True,
        其 ResidualAttentionBlock.forward 会将 self.parameters() (已冻结) 传给
        checkpoint(), 导致 backward 时 torch.autograd.grad 报错:
        "One of the differentiated Tensors does not require grad"

        解决: 在调用 to_shape_latents 时 detach, 切断通过 decoder transformer
        的梯度路径. cond_head_proj 和 cond_proj 仍可通过 point_feature 接收梯度.
        """
        encode_feature = torch.zeros(
            point_feature.shape[0], self.cond_length,
            self.config.word_embed_proj_dim,
            device=self.cond_head_proj.weight.device,
            dtype=self.cond_head_proj.weight.dtype,
        )
        encode_feature[:, 0] = self.cond_head_proj(point_feature[:, 0])
        shape_latents = self.point_encoder.to_shape_latents(point_feature[:, 1:].detach())
        encode_feature[:, 1:] = self.cond_proj(
            torch.cat([point_feature[:, 1:], shape_latents], dim=-1)
        )
        return encode_feature

    def train(self, mode=True, defrozen=False):
        """Override: 冻结原有层, 只训练 PlaneAware 新增模块.

        如果 defrozen=True 或 args.defrozen=True, 则全部微调.
        """
        # 父类逻辑: 冻结整个 point_encoder
        super().train(mode, defrozen)

        if not getattr(self, '_pae_initialized', False) or not mode:
            return

        encoder = self.point_encoder.model.shape_model.encoder

        if defrozen or getattr(self, '_defrozen_encoder', False):
            # 全部微调: 解冻整个编码器
            encoder.train()
            for param in encoder.parameters():
                param.requires_grad = True
        else:
            for name, param in encoder.named_parameters():
                param.requires_grad = name.startswith(("plane_grouping.", "bidi_rounds."))
        return self
