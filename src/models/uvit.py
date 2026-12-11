"""Conditional U-ViT with the parameter layout of the official ImageNet64 checkpoint.

Adapted from baofff/U-ViT, revision ce551708dc9cde9818d2af7d84dfadfeb7bd9034.
See LICENSE.uvit for the upstream license.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class PatchEmbed(nn.Module):
    def __init__(self, *, in_chans, embed_dim, patch_size):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, image):
        return self.proj(image).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, *, dim, num_heads, qkv_bias):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens):
        batch, length, dim = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, length, 3, self.num_heads, dim // self.num_heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).float().unbind(0)
        attended = F.scaled_dot_product_attention(query, key, value)
        return self.proj(attended.transpose(1, 2).reshape(batch, length, dim))


class Mlp(nn.Module):
    def __init__(self, *, dim, mlp_ratio):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, tokens):
        return self.fc2(F.gelu(self.fc1(tokens)))


class Block(nn.Module):
    def __init__(self, *, dim, num_heads, mlp_ratio, qkv_bias, skip, use_checkpoint):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim=dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim=dim, mlp_ratio=mlp_ratio)
        self.skip_linear = nn.Linear(2 * dim, dim) if skip else None
        self.use_checkpoint = use_checkpoint

    def forward(self, tokens, skip=None):
        if self.use_checkpoint and torch.is_grad_enabled():
            return checkpoint(self._block, tokens, skip, use_reentrant=False)
        return self._block(tokens, skip)

    def _block(self, tokens, skip):
        if self.skip_linear is not None:
            tokens = self.skip_linear(torch.cat([tokens, skip], dim=-1))
        tokens = tokens + self.attn(self.norm1(tokens))
        return tokens + self.mlp(self.norm2(tokens))


class UViT(nn.Module):
    def __init__(
        self,
        *,
        img_size,
        patch_size,
        in_chans,
        embed_dim,
        depth,
        num_heads,
        mlp_ratio,
        qkv_bias,
        num_classes,
        use_checkpoint,
    ):
        super().__init__()
        if img_size % patch_size or depth % 2 or embed_dim % 2 or embed_dim % num_heads:
            raise ValueError("Incompatible patch grid, block depth or attention dimensions")
        self.grid = img_size // patch_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.patch_embed = PatchEmbed(in_chans=in_chans, embed_dim=embed_dim, patch_size=patch_size)
        self.label_emb = nn.Embedding(num_classes, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid**2 + 2, embed_dim))
        half = embed_dim // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("time_frequencies", frequencies, persistent=False)
        block = dict(
            dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            use_checkpoint=use_checkpoint,
        )
        self.in_blocks = nn.ModuleList(Block(skip=False, **block) for _ in range(depth // 2))
        self.mid_block = Block(skip=False, **block)
        self.out_blocks = nn.ModuleList(Block(skip=True, **block) for _ in range(depth // 2))
        self.norm = nn.LayerNorm(embed_dim)
        self.decoder_pred = nn.Linear(embed_dim, patch_size**2 * in_chans)
        self.final_layer = nn.Conv2d(in_chans, in_chans, kernel_size=3, padding=1)

    def forward(self, x, timesteps, y):
        phase = timesteps[:, None].float() * self.time_frequencies
        time = torch.cat([phase.cos(), phase.sin()], dim=-1)
        tokens = torch.cat([self.label_emb(y)[:, None], time[:, None], self.patch_embed(x)], dim=1)
        tokens = tokens + self.pos_embed
        skips = []
        for block in self.in_blocks:
            tokens = block(tokens)
            skips.append(tokens)
        tokens = self.mid_block(tokens)
        for block in self.out_blocks:
            tokens = block(tokens, skips.pop())
        patches = self.decoder_pred(self.norm(tokens))[:, 2:]
        # The checkpoint stores pixels of each patch in (row, column, channel) order.
        batch = x.shape[0]
        grid, patch = self.grid, self.patch_size
        pixels = patches.reshape(batch, grid, grid, patch, patch, self.in_chans)
        image = pixels.permute(0, 5, 1, 3, 2, 4).reshape(batch, self.in_chans, grid * patch, grid * patch)
        return self.final_layer(image)
