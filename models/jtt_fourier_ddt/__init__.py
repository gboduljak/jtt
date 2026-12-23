from typing import Literal, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from models.jtt.components import (CrossAttention, FinalLayer, JtTBlock,
                                   RMSNorm, SwiGLUFFN, TimestepEmbedder,
                                   get_1d_sincos_pos_embed_from_grid, modulate)
from models.jtt_fourier import get_continuous_sincos_embed


class JtTDecoderBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.xattn = CrossAttention(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            attn_drop=attn_drop,
            proj_drop=proj_drop
        )
        self.norm1 = RMSNorm(
            hidden_size,
            eps=1e-6
        )
        self.norm2 = RMSNorm(
            hidden_size,
            eps=1e-6
        )
        self.norm3 = RMSNorm(
            hidden_size,
            eps=1e-6
        )
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFFN(hidden_size, mlp_hidden_dim, drop=proj_drop)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 8 * hidden_size, bias=True)
        )
    def forward(self, x, t, c, attn_mask=None):
        # x: b, n, d
        # t: b, d
        # c: b, m, d
        (
            shift_mxa,
            scale_mxa,
            shift_cond_mxa,
            scale_cond_mxa,
            gate_mxa,
            shift_mlp,
            scale_mlp,
            gate_mlp
        ) = (
            self.adaLN_modulation(t)
            .chunk(8, dim=1)
        )
        x = x + (
            gate_mxa.unsqueeze(1) * self.xattn(
                modulate(self.norm1(x), shift_mxa, scale_mxa),
                modulate(self.norm2(c), shift_cond_mxa, scale_cond_mxa),
                attn_mask
            )
        )
        x = x + (
            gate_mlp.unsqueeze(1) * self.mlp(
                modulate(self.norm3(x), shift_mlp, scale_mlp)
            )
        )
        return x


class JtT(nn.Module):
    def __init__(
        self,
        traj_length=24,
        in_channels=2,
        hidden_size=1024,
        frame_feature_size=384,
        frame_feature_patch_size=14,
        depth=24,
        decoder_depth=4,
        num_heads=16,
        mlp_ratio=4.0,
        attn_drop=0.0,
        proj_drop=0.0,
        num_freq_bands=8,
        sample_channels=3,
        sample_patch_size=3,
        sample_method: Literal["bilinear", "nearest"] = "bilinear",
        cond_channels=0
    ):
        super().__init__()
        self.cond_channels = cond_channels
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.frame_feature_size = frame_feature_size
        self.frame_feature_patch_size = frame_feature_patch_size
        self.traj_length = traj_length
        self.num_freq_bands = num_freq_bands
        self.sample_channels = sample_channels
        self.sample_patch_size = sample_patch_size
        self.sample_method = sample_method
        # Each (x,y) coordinate pair results in 2 * 2 * num_freq_bands features
        self.fourier_dim = (
            2 * self.in_channels * num_freq_bands
        )
        # time embed
        self.embed_time = TimestepEmbedder(hidden_size)
        if cond_channels > 0:
            self.embed_cond = nn.Linear(cond_channels, hidden_size)
        # track embed
        # projects to model dim
        self.track_proj = nn.Linear(
            in_features=(
                self.sample_channels * (self.sample_patch_size**2) +
                self.traj_length * (in_channels + self.fourier_dim)
            ),
            out_features=hidden_size
        )
        # frame embed
        self.frame_proj = nn.Linear(frame_feature_size, hidden_size)
        self.frame_index_embed = nn.Parameter(
            torch.zeros(1, traj_length, hidden_size),
            requires_grad=False
        )
        # read
        self.read = JtTDecoderBlock(
            hidden_size,
            num_heads,
            mlp_ratio=mlp_ratio,
            attn_drop=0,
            proj_drop=0
        )
        # transformer
        self.encoder_blocks = nn.ModuleList([
            JtTBlock(
                hidden_size,
                num_heads,
                mlp_ratio=mlp_ratio,
                attn_drop=(attn_drop if (
                    depth // 4 * 3 > i >= depth // 4) else 0.0),
                proj_drop=(proj_drop if (
                    depth // 4 * 3 > i >= depth // 4) else 0.0)
            )
            for i in range(depth - decoder_depth)
        ])
        self.decoder_blocks = nn.ModuleList([
            JtTDecoderBlock(
                hidden_size,
                num_heads,
                mlp_ratio=mlp_ratio,
                attn_drop=0,
                proj_drop=0
            )
            for i in range(2 * decoder_depth)
        ])

        # linear predict
        self.final_layer = FinalLayer(
            hidden_size,
            traj_length * self.out_channels
        )
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize frame index
        frame_index_embed = get_1d_sincos_pos_embed_from_grid(
            self.frame_index_embed.shape[-1],
            torch.arange(self.frame_index_embed.shape[-2]),
        )
        self.frame_index_embed.data.copy_(
            torch.from_numpy(frame_index_embed).float().unsqueeze(0)
        )

        nn.init.normal_(self.embed_time.mlp[0].weight, std=0.02)
        nn.init.normal_(self.embed_time.mlp[2].weight, std=0.02)

        for block in (self.encoder_blocks + self.decoder_blocks):
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def embed_tracks(
        self,
        x: torch.Tensor,
        map: torch.Tensor,
        return_pre_proj: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # x: [b, t, n, 2] (usually normalized coords)
        # Pull patch size from model (defaulting to 3 if not set)
        patch_size = self.sample_patch_size
        radius = patch_size // 2
        # 1. Split into absolute queries (t=0) and relative offsets (t>0)
        queries = x[:, 0]  # [b, n, 2]
        offsets = x[:, 1:]  # [b, t - 1, n, 2]
        sampled = None
        if self.sample_channels > 0:
          # 2. Setup patch offsets in normalized coordinate space [-1, 1]
          # Because align_corners=True, the distance between pixels is 2 / (dim - 1)
          b, c, h, w = map.shape
          step_x = 2.0 / max(w - 1, 1)
          step_y = 2.0 / max(h - 1, 1)
          # Create a local grid for the patch (e.g., -1, 0, 1)
          dy = torch.arange(
              -radius, radius + 1,
              device=x.device, dtype=x.dtype
          ) * step_y
          dx = torch.arange(
              -radius, radius + 1,
              device=x.device, dtype=x.dtype
          ) * step_x
          # Create 2D meshgrid of offsets
          grid_y, grid_x = torch.meshgrid(dy, dx, indexing='ij')
          # [patch_size, patch_size, 2]
          patch_offsets = torch.stack([grid_x, grid_y], dim=-1)
          # [1, 1, patch_size^2, 2]
          patch_offsets = patch_offsets.view(1, 1, -1, 2)
          # q: [b, n, 1, 2] + o: [1, 1, patch_size^2, 2] -> [b, n, patch_size^2, 2]
          patch_queries = queries[..., :2].unsqueeze(2) + patch_offsets
          # 3. Grid Sampling RGB Features based on patch locations
          sampled = F.grid_sample(
              map,
              patch_queries,
              mode=self.sample_method,
              padding_mode='zeros',
              align_corners=True
          )  # Output shape: [b, c, n, patch_size^2]
          # Flatten the spatial patch dimension into the channel dimension
          sampled = rearrange(sampled, "b c n p -> b n (c p)")
        # 4. Fourier featurization
        fourier_feats = get_continuous_sincos_embed(
            x,
            self.num_freq_bands
        )
        query_coords = queries
        query_fourier = fourier_feats[:, 0]
        offset_coords = rearrange(offsets, "b t n d -> b n (t d)")
        offset_fourier = rearrange(
            fourier_feats[:, 1:],
            "b t n d -> b n (t d)"
        )
        # 5. Final Combination
        if sampled is not None:
          track_feats = torch.cat(
              [
                  sampled,
                  query_coords,
                  query_fourier,
                  offset_coords,
                  offset_fourier
              ],
              dim=-1
          )
        else:
          track_feats = torch.cat(
              [
                  query_coords,
                  query_fourier,
                  offset_coords,
                  offset_fourier
              ],
              dim=-1
          )
        track_tokens = self.track_proj(track_feats)
        # type: ignore
        return (track_tokens, track_feats) if return_pre_proj else track_tokens

    def embed_frames(self, f: torch.Tensor, p: torch.Tensor, r: torch.Tensor):
        # f: [b, t, h, w, d]
        # p: [b, t, h*w, 2] - initial (repeated) patch positions
        b, t, h, w, *_ = f.shape
        patch_coord_embeds = self.embed_tracks(p, r)  # type: ignore
        patch_coord_embeds = repeat(
            patch_coord_embeds,
            "b (h w) d -> b t h w d",
            t=t, h=h, w=w
        )
        frame_index_embeds = repeat(
            self.frame_index_embed[:, :t],
            "() t d -> b t h w d",
            b=b, h=h, w=w
        )
        f = self.frame_proj(f)
        return rearrange(
            (f + patch_coord_embeds + frame_index_embeds),  # type: ignore
            "b t h w d -> b (t h w) d"
        )

    def forward(self, x, t, f, p, s, m, d=None, d_keep=None, point_mask=None, r=None):
        # track embeddings
        x = self.embed_tracks(x, s)
        # time embeddings
        t = self.embed_time(t)
        if self.cond_channels > 0 and d is not None:
            c = self.embed_cond(d)
            if d_keep is not None:
                c = c * d_keep.unsqueeze(-1).to(c.dtype)
            t = t + c
        # frame embeddings
        f = self.embed_frames(f, p, s)
        if m.dim() == 1 and point_mask is None:
            # get support points
            x_supp = x[:, m, :] # type: ignore
            # encode support
            h = x_supp
            # read
            h = self.read(h, t, x if r is None else x[:, r, :])
            # encode
            for block in self.encoder_blocks:
                h = block(h, t, f)
            # decode all
            for block in self.decoder_blocks:
                x = block(x, t, h)
            # overwrite known
            x[:, m, :] = h
        else:
            assert r is None, "r needs one support mask for the batch and no padding"
            x = self.forward_tokens_masked(x, t, f, m, point_mask)
        # project back to coordinate space
        x = self.final_layer(x, t)
        x = rearrange(x, "b n (t d) -> b t n d", d=self.in_channels)
        return x

    def forward_tokens_masked(self, x, t, f, m, point_mask=None):
        b, n, dim = x.shape
        if m.dim() == 1:
            m = m[None].expand(b, -1)
        if point_mask is not None:
            m = m & point_mask
        num_support = int(m.sum(dim=1).max())
        order = torch.argsort(
            (~m).to(torch.uint8), dim=1, stable=True
        )[:, :num_support]
        index = order[..., None].expand(-1, -1, dim)
        support_keys = rearrange(torch.gather(m, 1, order), "b k -> b () () k")
        track_keys = None
        if point_mask is not None:
            track_keys = rearrange(point_mask, "b n -> b () () n")
        # get support points
        h = torch.gather(x, 1, index)
        # read
        h = self.read(h, t, x, track_keys)
        # encode
        for block in self.encoder_blocks:
            h = block(h, t, f, support_keys)
        # decode all
        for block in self.decoder_blocks:
            x = block(x, t, h, support_keys)
        # overwrite known
        x = torch.where(m[..., None], x.scatter(1, index, h.to(x.dtype)), x)
        return x


def JtT_XS(**kwargs):
    return JtT(depth=6, hidden_size=192, num_heads=3, **kwargs)


def JtT_S(**kwargs):
    return JtT(depth=12, hidden_size=384, num_heads=6, **kwargs)


def JtT_B(**kwargs):
    return JtT(depth=12, hidden_size=768, num_heads=12, **kwargs)


def JtT_L(**kwargs):
    return JtT(depth=24, hidden_size=1024, num_heads=16, **kwargs)


JtT_models = {
    'XS': JtT_XS,
    'S': JtT_S,
    'B': JtT_B,
    'L': JtT_L,
}
