import numpy as np
import torch
import torch.nn.functional as nnf
from torch import nn
from transformers import AutoModelForCausalLM
from polybuilding.miche.encode import load_model
from polybuilding.models.shape_opt_v2 import ShapeOPTConfig

from einops import repeat


class SingleGPT(nn.Module):
    def __init__(self, args):
        super().__init__()

        self.args = args
        self.point_encoder = load_model(getattr(args, "shapevae_checkpoint", None))
        self.cond_length = 257
        self.cond_dim = 768

        self.n_discrete_size = args.n_discrete_size
        self.max_seq_ratio = self.args.max_seq_ratio
        self.line_per_token = 6
        self.pad_id = -1
        self.max_vertices = args.max_vertices
        self.max_ref = getattr(args, 'max_ref', 30)

        self.max_length = int(args.n_max_lines * self.line_per_token * self.max_seq_ratio + 3 + self.cond_length)
        self.gen_max_length = int(args.gen_n_max_lines * self.line_per_token * self.max_seq_ratio + 3 + self.cond_length)

        self.coor_continuous_range = (-0.5, 0.5)

        # BOS(0) + EOS(1) + PAD(2) + 坐标(3~num_tokens+2) + FACE + ADJ + SEP + max_ref REFs
        vocab_size = self.n_discrete_size + 6 + self.max_ref
        config_options = dict(
            n_positions=self.max_length,
            max_position_embeddings=self.max_length,
            vocab_size=vocab_size,
        )
        if args.llm:
            self.config = ShapeOPTConfig.from_pretrained(args.llm, **config_options)
        else:
            self.config = ShapeOPTConfig(
                hidden_size=1024, ffn_dim=4096, num_attention_heads=16,
                num_hidden_layers=24, do_layer_norm_before=False, **config_options,
            )

        self.bos_token_id = 0
        self.eos_token_id = 1
        self.pad_token_id = 2

        self.config.bos_token_id = self.bos_token_id #序列开始的标志
        self.config.eos_token_id = self.eos_token_id #序列结束的标志
        self.config.pad_token_id = self.pad_token_id #用于填充 batch 中较短序列的占位符
        self.config._attn_implementation ="flash_attention_2"
        self.config.n_discrete_size = self.n_discrete_size # 坐标的量化等级
        self.config.face_per_token = self.line_per_token #面编码相关的步长（通常设为 9）。这用于计算总序列长度
        self.config.cond_length = self.cond_length # 条件特征的长度（256个特征 + 1个全局特征）
        self.config.max_vertices = args.max_vertices
        self.config.word_embed_proj_dim = self.config.hidden_size # 确保输入的 Embedding 与 Transformer 内部的隐藏层维度一致。如果不一致，需要线性层来投影，这里强制对齐以简化结构

        #使用 from_config 而不是 from_pretrained 意味着不加载 args.llm (OPT-350m) 的预训练权重
        self.transformer = AutoModelForCausalLM.from_config(
            config=self.config, attn_implementation="flash_attention_2", torch_dtype=torch.float16
        )

        self.cond_head_proj = nn.Linear(self.cond_dim, self.config.word_embed_proj_dim)
        self.cond_proj = nn.Linear(self.cond_dim * 2, self.config.word_embed_proj_dim)

        self.train()

    def loop_detokenize(self, input_ids, normalize: bool = True):
        """
        将 token 序列反序列化为顶点坐标和多边形面。

        Args:
            input_ids: B x L token id 张量
            normalize: 是否将坐标从整数 token 空间归一化到 [-0.5, 0.5]。
                       默认 True；若为 False，输出保留为整数格点坐标，
                       便于后续按格点 eps=0.5 合并。

        返回: list of (vertices, rings)，长度为 batch_size
              vertices: np.ndarray (V, 3)，已去重的顶点坐标
              rings: list of list[int]，每个面的顶点编号（0-indexed）
        """
        from polybuilding.utils import TokenVocabV4, detokenize_rings_v4

        input_ids = input_ids.reshape(input_ids.shape[0], -1)  # B x L
        batch_size = input_ids.shape[0]
        vocab = TokenVocabV4(num_tokens=self.n_discrete_size, max_ref=self.max_ref)

        results = []
        for i in range(batch_size):
            seq = [t for t in input_ids[i].cpu().tolist() if t != self.pad_id]
            vertices, rings = detokenize_rings_v4(seq, vocab, normalize=normalize)
            results.append((vertices, rings))

        return results

    def train(self, mode: bool = True, defrozen: bool = False):
        super().train(mode)
        if hasattr(self,"point_encoder"):
            self.point_encoder.eval()
            for param in self.point_encoder.parameters():
                param.requires_grad = False

    def forward(self, data_dict: dict, is_eval: bool = False, normalize: bool = True) -> dict:
        if not is_eval:
            return self.train_one_step(data_dict)
        else:
            return self.generate(data_dict, normalize=normalize)

    def pad_id_and_attn(self, input_ids, attention_mask, face_ids = None): # same
        # reserve one space for `bos`, the pad_id will be replaced to `bos`
        place_holder = torch.ones_like(input_ids[:, [0]])   # batch x 1
        # prepare input_ids and attention_mask for transformers
        # TokenVocabV4 已经将 token ID 对齐到模型内部空间（坐标+COORD_OFFSET，结构 token 在高位），无需再做偏移
        input_ids[~attention_mask.bool()] = self.pad_token_id # in transformers pad token id is only used for init nn.embedding which we won't use
        if face_ids is None:
            face_ids = repeat(torch.arange(0, self.face_per_token, device=input_ids.device), 'f -> b (k f)', b=input_ids.shape[0], k=input_ids.shape[1]//self.face_per_token) + 3
        #[Token1, Token2, ..., PAD] -> [BOS, Token1, Token2, ..., EOS, PAD...]
        input_ids = torch.cat( #在序列的最前面拼接 bos_token_id (0)，在最后面拼接 pad_token_id (2)
            (place_holder * self.bos_token_id, input_ids, place_holder * self.pad_token_id),
            dim=1
        )
        input_ids[torch.arange(0, input_ids.shape[0]), attention_mask.sum(dim=1).long()+1] = self.eos_token_id #在序列的有效内容结束处插入 eos_token_id (1)

        face_ids[~attention_mask.bool()] = self.pad_token_id
        face_ids = torch.cat(
            (place_holder * self.bos_token_id, face_ids, place_holder * self.pad_token_id),
            dim=1
        )
        face_ids[torch.arange(0, face_ids.shape[0]), attention_mask.sum(dim=1).long()+1] = self.eos_token_id

        attention_mask = torch.cat(
            (place_holder, place_holder, attention_mask, ),
            dim=1
        )
        # length
        return input_ids, face_ids, attention_mask

    def process_point_feature(self, point_feature):
        encode_feature = torch.zeros(point_feature.shape[0], self.cond_length, self.config.word_embed_proj_dim,
                                    device=self.cond_head_proj.weight.device, dtype=self.cond_head_proj.weight.dtype)
        encode_feature[:, 0] = self.cond_head_proj(point_feature[:, 0])
        shape_latents = self.point_encoder.to_shape_latents(point_feature[:, 1:])
        encode_feature[:, 1:] = self.cond_proj(torch.cat([point_feature[:, 1:], shape_latents], dim=-1))

        return encode_feature

    def encode_condition(self, data_dict):
        return self.point_encoder.encode_latents(data_dict["pc_normal"])

    def train_one_step(self, data_dict: dict) -> dict:
        point_feature = self.encode_condition(data_dict)
        with torch.no_grad():
            assert "sequence" in data_dict
            input_ids = data_dict['sequence']
            face_ids = data_dict['id_sequence']
            attention_mask = input_ids != self.pad_id

            sequence_max_length = attention_mask.sum(dim=1).max()

            input_ids = input_ids[:, :sequence_max_length]
            attention_mask = attention_mask[:, :sequence_max_length]
            face_ids = face_ids[:, :sequence_max_length]

            # detokenize_check = self.loop_detokenize(input_ids)
            # assert torch.all(data_dict['faces']!=-1,dim=-1).sum() == torch.all(torch.all(detokenize_check == detokenize_check, dim=-1),dim=-1).sum()
            input_ids, face_ids, attention_mask = self.pad_id_and_attn(input_ids, attention_mask, face_ids=face_ids)

        # add cond_length to attention mask
        pad_attention_mask = torch.ones((attention_mask.shape[0], self.cond_length), device=attention_mask.device, dtype=attention_mask.dtype)
        attention_mask = torch.concatenate((pad_attention_mask, attention_mask), dim=1)

        processed_point_feature = self.process_point_feature(point_feature=point_feature)

        output = self.transformer(
            inputs_embeds = processed_point_feature,
            input_ids=input_ids,
            face_ids=face_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        # compute loss with shift token right
        logit = output.logits[:, self.cond_length-1:-1]  # batch x ntoken x vocab
        label = input_ids[:, 0:]  # batch x ntoken
        masks = attention_mask[:, self.cond_length-1:-1]  # batch x ntoken
        # also predict bos token
        loss_per_token = nnf.cross_entropy(
            logit.permute(0, 2, 1),  # batch x vocab x ntoken
            label,
            reduction='none'
        )  # batch x ntoken
        final_loss = torch.sum(loss_per_token * masks) / (torch.sum(masks) + 1e-8)
        data_dict['loss'] = final_loss

        return data_dict

    @torch.no_grad()
    def generate(self, data_dict, normalize: bool = True) -> dict:

        point_feature = self.encode_condition(data_dict)
        processed_point_feature = self.process_point_feature(point_feature)
        generate_length = self.gen_max_length - self.cond_length
        net_device = next(self.parameters()).device
        outputs = torch.ones(point_feature.shape[0], generate_length).long().to(net_device) * self.eos_token_id
        # batch x ntokens
        if self.args.num_beams is not None and "pc_normal" in data_dict:
            results = self.transformer.generate(
                inputs_embeds=processed_point_feature,
                max_new_tokens=generate_length,  # all faces plus two
                num_beams=self.args.num_beams,
                bos_token_id=self.bos_token_id,
                eos_token_id=self.eos_token_id,
                pad_token_id=self.pad_token_id,
            )
        else:
            results = self.transformer.generate(
                inputs_embeds = processed_point_feature,
                max_new_tokens = generate_length, # all faces plus two
                do_sample=True,
                top_k=50,
                top_p=0.95,
                bos_token_id = self.bos_token_id,
                eos_token_id = self.eos_token_id,
                pad_token_id = self.pad_token_id,
            )
        assert results.shape[1] <= generate_length # B x ID  bos is not included since it's predicted
        outputs[:, :results.shape[1]] = results
        # batch x ntokens ====> batch x ntokens x D
        outputs = outputs[:, 1: -1] # eos and bos removed

        outputs[outputs == self.bos_token_id] = self.pad_id
        outputs[outputs == self.eos_token_id] = self.pad_id
        outputs[outputs == self.pad_token_id] = self.pad_id

        # TokenVocabV4 的 token ID 已与模型内部 ID 一致，无需再做 -3 偏移
        raw_outputs = outputs.clone()
        gen_mesh = self.loop_detokenize(outputs, normalize=normalize)

        return gen_mesh, raw_outputs
