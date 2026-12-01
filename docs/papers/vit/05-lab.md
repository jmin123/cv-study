# 5. PyTorch 실습 — 작은 ViT 구현하고 검증하기

외부 데이터셋을 내려받지 않고 CPU에서 작은 ViT(`TinyViT`)를 실행해 **패치 임베딩 등가성, 토큰 시퀀스 모양, 어텐션 가중치 합, 역전파 경로**를 검증해 봅니다. 아래 코드를 `tiny_vit_demo.py`로 저장해 `python tiny_vit_demo.py`로 실행하거나, 이 저장소의 `cv_models/vit.py`와 `tests/test_vit.py`로 바로 테스트할 수 있습니다.

## 작은 ViT의 텐서 크기 따라가기

실습 모델은 `32×32` RGB 이미지에 `P = 8` 패치, 은닉 차원 `D = 64`, 어텐션 헤드 `h = 4`(헤드당 `d_k = 16`), 인코더 층 `L = 2`, MLP 내부 차원 `128`, 클래스 수 `10`을 사용합니다.

| 단계 | 배치 2장의 텐서 크기 | 설명 |
|---|---|---|
| 입력 이미지 | `(2, 3, 32, 32)` | RGB 3채널, `32×32` 크기 |
| 패치 임베딩 (`Conv2d(3, 64, 8, 8)` 후 변환) | `(2, 16, 64)` | `4 × 4 = 16`개 패치 |
| `[class]` 토큰 추가 + 위치 임베딩 덧셈 (`z₀`) | `(2, 17, 64)` | `16 + 1 = 17`개 토큰 |
| 멀티헤드 `Q, K, V` | `(2, 4, 17, 16)` | `4`개 헤드 × `16`차원 |
| 어텐션 가중치 행렬 `A` | `(2, 4, 17, 17)` | 마지막 축(행)의 합 = `1.0` |
| Encoder 블록 2층 통과 후 | `(2, 17, 64)` | 모든 층에서 모양 유지 |
| `[class]` 토큰 추출 + `LN` + `Linear(64, 10)` | `(2, 10)` | 10개 클래스 로짓 |

## 실행하고 구조·역전파 확인하기

```python
import math
import torch
from torch import nn


class PatchEmbedding(nn.Module):
    def __init__(self, image_size: int, patch_size: int, in_channels: int, embed_dim: int):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("이미지 크기는 패치 크기로 나누어떨어져야 합니다.")
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, D, H/P, W/P) -> (B, N, D)
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim은 num_heads로 나누어떨어져야 합니다.")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # 각각 (B, h, M, d_k)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = scores.softmax(dim=-1)           # (B, h, M, M)
        attended = attn_weights @ v                     # (B, h, M, d_k)
        merged = attended.transpose(1, 2).reshape(batch, tokens, dim)
        return self.out_proj(merged), attn_weights


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_weights = self.attn(self.norm1(x))
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class TinyViT(nn.Module):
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
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        num_tokens = self.patch_embed.num_patches + 1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens, embed_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [TransformerEncoderBlock(embed_dim, num_heads, mlp_dim) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, height, width = images.shape
        if height != self.image_size or width != self.image_size:
            raise ValueError(f"입력 공간 크기는 ({self.image_size}, {self.image_size})여야 합니다.")

        patches = self.patch_embed(images)
        cls_tokens = self.cls_token.expand(batch, -1, -1)
        x = torch.cat((cls_tokens, patches), dim=1) + self.pos_embed

        last_attn = None
        for block in self.blocks:
            x, last_attn = block(x)
        cls_out = self.norm(x[:, 0])
        return self.head(cls_out), last_attn


def has_gradient(tensor: torch.Tensor | None) -> bool:
    return (
        tensor is not None
        and bool(torch.isfinite(tensor).all().item())
        and tensor.abs().max().item() > 0
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    model = TinyViT()
    images = torch.randn(2, 3, 32, 32, requires_grad=True)
    logits, attn_weights = model(images)

    assert logits.shape == (2, 10)
    assert attn_weights.shape == (2, 4, 17, 17)
    torch.testing.assert_close(attn_weights.sum(dim=-1), torch.ones(2, 4, 17))

    # 패치 임베딩 Conv2d와 수동 펼치기 + 선형 연산의 등가성 확인
    manual_patches = images.unfold(2, 8, 8).unfold(3, 8, 8)
    manual_patches = manual_patches.permute(0, 2, 3, 1, 4, 5).reshape(2, 16, -1)
    weight = model.patch_embed.proj.weight.reshape(64, -1)
    bias = model.patch_embed.proj.bias
    manual_embed = manual_patches @ weight.T + bias
    torch.testing.assert_close(model.patch_embed(images), manual_embed, atol=1e-5, rtol=1e-5)

    # 역전파 확인: [class] 토큰, 위치 임베딩, 패치 투영층 모두 기울기를 받는지 검사
    loss = logits.square().mean()
    loss.backward()
    assert has_gradient(images.grad)
    assert has_gradient(model.cls_token.grad)
    assert has_gradient(model.pos_embed.grad)
    assert has_gradient(model.patch_embed.proj.weight.grad)
    print("shape, patch equivalence, attention sum, backward: PASS")
```

## 코드를 수식과 연결하기 { #code-and-equation }

- `torch.cat((cls_tokens, patches), dim=1) + self.pos_embed`: [1장](01-patches.md)의 Equation (1)입니다. `cls_token`은 `(1, 1, D)` 파라미터로 두고 `expand(batch, -1, -1)`로 배치 크기만큼 복제해 패치 앞에 붙입니다.
- `scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)`: [2장](02-attention.md)의 Scaled Dot-Product Attention입니다. `qkv` 선형층 하나로 `Q, K, V`를 한꺼번에 계산한 뒤 `unbind(0)`으로 나누면 구현이 간결해집니다.
- `x = x + attn_out`과 `x = x + self.mlp(self.norm2(x))`: [3장](03-architecture.md)의 Pre-LN Equation (2)–(3)에 해당합니다.
- `cls_out = self.norm(x[:, 0])`: Equation (4)입니다. 0번 인덱스(`[class]` 토큰)만 꺼내 `LayerNorm`을 거친 뒤 분류 헤드에 넘깁니다.

## 직접 바꿔 보는 실험 { #try-it }

- `patch_size=4`로 바꾸면 토큰 수 `M`과 `attn_weights.shape`가 어떻게 변할지 먼저 계산한 뒤 실행해 보세요. (`32÷4 = 8` → `64 + 1 = 65`개 토큰, `(2, 4, 65, 65)`)
- `embed_dim=64, num_heads=5`처럼 나누어떨어지지 않는 값을 넣어 어떤 예외가 발생하는지 확인해 보세요.
- `cls_out = self.norm(x[:, 0])` 대신 모든 패치 토큰의 평균 `self.norm(x[:, 1:].mean(dim=1))`을 쓰면 `self.cls_token.grad`에 어떤 변화가 생길지 예상해 본 뒤 확인해 보세요.

!!! warning "실습 통과와 분류 성능은 다릅니다"
    위 코드의 `PASS` 출력은 무작위 텐서에서 모델의 **입출력 크기, 패치 투영 등가성, 어텐션 정규화, 역전파 경로**가 정상 동작함을 뜻합니다. 실제 분류 정확도를 논하려면 데이터셋 학습과 별도 검증 평가를 수행해야 하며, 소형 모델의 결과를 원 논문의 ImageNet 수치와 직접 비교하면 안 됩니다.

저장소 전체 테스트를 실행하려면 PyTorch가 설치된 환경에서 다음 명령을 실행하세요.

```bash
python -m unittest discover -s tests -v
```

[ViT 목차](index.md) · **이전** [4. 논문 실험 읽기](04-results.md) · **다음** [6. 이해도 확인과 정리](06-quiz.md)
