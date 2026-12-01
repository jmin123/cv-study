"""학습용 소형 Vision Transformer (Pre-LN Transformer Encoder).

원 논문 대규모 사전학습(ImageNet-21k / JFT-300M) 설정을 재현하는 모델이 아닙니다.
기본 입력: (N, 3, 32, 32)
기본 출력: logits (N, num_classes)
"""
from __future__ import annotations

import math

import torch
from torch import nn


class PatchEmbedding(nn.Module):
    """이미지를 겹치지 않는 P×P 패치로 분할해 D차원 토큰 시퀀스로 투영."""

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 64,
    ) -> None:
        super().__init__()
        if min(image_size, patch_size, in_channels, embed_dim) <= 0:
            raise ValueError('크기와 채널·차원 수는 모두 양의 정수여야 합니다.')
        if image_size % patch_size != 0:
            raise ValueError('image_size는 patch_size로 나누어떨어져야 합니다.')

        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError('입력 텐서는 (N, C, H, W) 4차원이어야 합니다.')
        _, _, height, width = x.shape
        if height != self.image_size or width != self.image_size:
            raise ValueError(
                f'입력 공간 크기는 ({self.image_size}, {self.image_size})여야 합니다.'
            )
        # (N, C, H, W) -> (N, D, H/P, W/P) -> (N, num_patches, D)
        return self.proj(x).flatten(2).transpose(1, 2)


class MultiHeadSelfAttention(nn.Module):
    """Scaled Dot-Product 기반 Multi-Head Self-Attention."""

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        if embed_dim <= 0 or num_heads <= 0:
            raise ValueError('embed_dim과 num_heads는 양의 정수여야 합니다.')
        if embed_dim % num_heads != 0:
            raise ValueError('embed_dim은 num_heads로 나누어떨어져야 합니다.')

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = scores.softmax(dim=-1)
        attended = attn_weights @ v
        merged = attended.transpose(1, 2).reshape(batch, tokens, dim)
        out = self.out_proj(merged)
        if return_attention:
            return out, attn_weights
        return out


class TransformerEncoderBlock(nn.Module):
    """Pre-LN 구조의 ViT Transformer Encoder 블록."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int) -> None:
        super().__init__()
        if mlp_dim <= 0:
            raise ValueError('mlp_dim은 양의 정수여야 합니다.')

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, embed_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_attention:
            attn_out, attn_weights = self.attn(self.norm1(x), return_attention=True)
            x = x + attn_out
            x = x + self.mlp(self.norm2(x))
            return x, attn_weights
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TinyViT(nn.Module):
    """교육용 소형 Vision Transformer.

    기본 설정: image_size=32, patch_size=8 (16 패치 + 1 [class] 토큰 = 17 토큰),
    embed_dim=64, depth=2, num_heads=4, mlp_dim=128.
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 8,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
        mlp_dim: int = 128,
    ) -> None:
        super().__init__()
        if depth <= 0:
            raise ValueError('depth는 양의 정수여야 합니다.')
        if num_classes <= 1:
            raise ValueError('num_classes는 2 이상이어야 합니다.')

        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        num_tokens = self.patch_embed.num_patches + 1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens, embed_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [TransformerEncoderBlock(embed_dim, num_heads, mlp_dim) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        images: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch = images.shape[0]
        patches = self.patch_embed(images)
        cls_tokens = self.cls_token.expand(batch, -1, -1)
        x = torch.cat((cls_tokens, patches), dim=1) + self.pos_embed

        last_attn: torch.Tensor | None = None
        for idx, block in enumerate(self.blocks):
            if return_attention and idx == len(self.blocks) - 1:
                x, last_attn = block(x, return_attention=True)
            else:
                x = block(x)
        cls_out = self.norm(x[:, 0])
        logits = self.head(cls_out)
        if return_attention:
            assert last_attn is not None
            return logits, last_attn
        return logits
