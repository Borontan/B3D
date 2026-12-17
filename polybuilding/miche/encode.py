"""Build the shape encoder used by PolyAnything and load Michelangelo weights."""

import torch
from torch import nn

from .michelangelo.models.tsal.sal_perceiver import AlignedShapeLatentPerceiver


class ShapeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Keep the module hierarchy used by the original Calgary checkpoints.
        self.model = nn.Module()
        self.model.shape_model = AlignedShapeLatentPerceiver(
            device=None, dtype=None, num_latents=256, embed_dim=64,
            point_feats=3, num_freqs=8, include_pi=False, heads=12, width=768,
            num_encoder_layers=8, num_decoder_layers=16, use_ln_post=True,
            init_scale=0.25, qkv_bias=False, use_checkpoint=True,
        )
        self.model.shape_projection = nn.Parameter(torch.zeros(768, 768))

    def encode_latents(self, surface):
        shape_embed, latents = self.model.shape_model.encode_latents(
            pc=surface[..., :3], feats=surface[..., 3:],
        )
        return torch.cat([shape_embed.unsqueeze(1), latents], dim=1)

    def to_shape_latents(self, latents):
        shape_model = self.model.shape_model
        encoded, _ = shape_model.encode_kl_embed(latents, sample_posterior=False)
        return shape_model.decode(encoded)


def load_model(checkpoint=None):
    model = ShapeEncoder()
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict({key: state[key] for key in model.state_dict()})
    return model
