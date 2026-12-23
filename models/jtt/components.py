# --------------------------------------------------------
# References:
# SiT: https://github.com/willisma/SiT
# Lightning-DiT: https://github.com/hustvl/LightningDiT
# --------------------------------------------------------
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from models.shared.grid_sampler import sample


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * (
            torch.rsqrt(variance + self.variance_epsilon)
        )
        return (self.weight * hidden_states).to(input_dtype)


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate(
            [np.zeros([extra_tokens, embed_dim]), pos_embed],
            axis=0
        )
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0
    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(
        embed_dim // 2,
        grid[0]
    )  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(
        embed_dim // 2,
        grid[1]
    )  # (H*W, D/2)
    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(
                start=0,
                end=half,
                dtype=torch.float32
            ) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat(
            [torch.cos(args), torch.sin(args)],
            dim=-1
        )
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])],
                dim=-1
            )
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LearnableFourierFeaturesEncoding(nn.Module):
    def __init__(
        self,
        pos_dim: int,
        embed_dim: int,
        mlp_dim: int,
        gamma=1.0
    ):
        super(LearnableFourierFeaturesEncoding, self).__init__()
        assert embed_dim % 2 == 0, 'number of fourier feature dimensions must be divisible by 2.'
        half_embed_dim = int(embed_dim / 2)
        self.w = nn.Parameter(
            torch.randn([half_embed_dim, pos_dim]) * (gamma ** 2)
        )
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim, bias=True),
            nn.SiLU(),
            nn.Linear(mlp_dim, embed_dim, bias=True),
        )
        self.register_buffer(
            "scale",
            torch.tensor(1.0 / np.sqrt(embed_dim))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [b, n, pos_dim]
        # w: [half_embed_dim, pos_dim]
        # w.T: [pos_dim, half_embed_dim]
        x = x @ self.w.T  # [b, n, half_embed_dim]
        f = self.scale * torch.cat(
            [torch.cos(x), torch.sin(x)],
            dim=-1
        )  # type: ignore # [b, n, embed_dim]
        y = self.mlp(f)  # [b, n, embed_dim]
        return y


class TrackEncoder(nn.Module):
    def __init__(self, embed_dim: int,  mlp_dim: int, pos_dim: int, fourier_dim: int, feature_dim: int, traj_length: int):
        super(TrackEncoder, self).__init__()
        self.lff = LearnableFourierFeaturesEncoding(
            pos_dim=pos_dim,
            embed_dim=fourier_dim,
            mlp_dim=mlp_dim
        )
        self.proj = nn.Linear(
            in_features=(
                feature_dim +
                traj_length * (2 + fourier_dim)
            ),
            out_features=embed_dim
        )

    def embed_coords(self, x: torch.Tensor):
        pos_feats = torch.cat(
            [x, self.lff(x)],
            dim=-1  # [b, t, n, 2 + d]
        )
        pos_feats = rearrange(
            pos_feats,
            "b t ... d -> b ... (t d)"
        )
        return pos_feats

    def forward(self, x: torch.Tensor, f: torch.Tensor):
        # x: [b,t,n,d]
        # f: [b,t,h,w,d]
        b, t, n, d = x.shape
        query_feats = sample(
            features=repeat(
                f[:, 0],
                "b h w d -> b k d h w",
                k=n
            ),
            coords=x[:, 0]  # query points
        )  # [b, n, d]
        pos_feats = self.embed_coords(x)  # [b n (t d)]
        h = torch.cat(
            [pos_feats, query_feats],
            dim=-1
        )  # [b, n, d]
        h = self.proj(h)
        return h


class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, qk_norm=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.q_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, rope, attn_mask=None):
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        # make torchscript happy (cannot use tensor as tuple)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = rope(q)
        k = rope(k)
        x = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop.p if self.training else 0.
        )
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, qk_norm=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.q_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, attn_mask=None):
        B, N, C = q.shape
        B, M, C = kv.shape
        q = (
            self.q(q)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        kv = (
            self.kv(kv)
            .reshape(B, M, 2, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        # make torchscript happy (cannot use tensor as tuple)
        k, v = kv[0], kv[1]
        q = self.q_norm(q)
        k = self.k_norm(k)
        x = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop.p if self.training else 0.,
        )
        x = (
            x
            .transpose(1, 2)
            .reshape(B, N, C)
        )
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        drop=0.0,
        bias=True
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x):
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.w3(self.ffn_dropout(hidden))


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(
            hidden_size,
            out_channels,
            bias=True
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class JtTBlock(nn.Module):

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.attn = SelfAttention(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            attn_drop=attn_drop,
            proj_drop=proj_drop
        )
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
        self.norm4 = RMSNorm(
            hidden_size,
            eps=1e-6
        )
        mlp_hidden_dim = int(hidden_size * mlp_ratio)

        self.mlp = SwiGLUFFN(hidden_size, mlp_hidden_dim, drop=proj_drop)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 11 * hidden_size, bias=True)
        )

    def forward(self, x, t, c, attn_mask=None):
        # x: b, n, d
        # t: b, d
        # c: b, m, d
        (
            shift_msa,
            scale_msa,
            gate_msa,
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
            .chunk(11, dim=1)
        )
        x = x + (
            gate_msa.unsqueeze(1) * self.attn(
                modulate(self.norm1(x), shift_msa, scale_msa),
                lambda x: x,
                attn_mask
            )
        )
        x = x + (
            gate_mxa.unsqueeze(1) * self.xattn(
                modulate(self.norm2(x), shift_mxa, scale_mxa),
                modulate(self.norm3(c), shift_cond_mxa, scale_cond_mxa)
            )
        )
        x = x + (
            gate_mlp.unsqueeze(1) * self.mlp(
                modulate(self.norm4(x), shift_mlp, scale_mlp)
            )
        )
        return x
