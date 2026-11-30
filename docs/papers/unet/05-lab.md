# 5. PyTorch 실습 — 작은 U-Net으로 원 찾기

두 장의 합성 이미지에서 원이 있는 위치를 픽셀별로 예측해 봅니다. 코드를 `tiny_unet_demo.py`로 저장하고, PyTorch가 설치된 환경에서 `python tiny_unet_demo.py`로 실행하세요. 데이터 생성과 계산은 CPU에서 이루어집니다.

## 인코더와 디코더의 크기 따라가기

이 실습은 풀링을 두 번 적용합니다. `3×3` 합성곱에 `padding=1`을 주면 높이와 너비가 유지됩니다. 풀링과 업샘플링 뒤 스킵 연결의 크기를 맞추기 위해 입력 높이와 너비는 각각 4의 배수로 제한합니다.

| 위치 | 배치 2장의 텐서 크기 `(N, C, H, W)` |
|---|---|
| 입력 | `(2, 1, 64, 64)` |
| 인코더 1의 스킵 | `(2, 8, 64, 64)` |
| 인코더 2의 스킵 | `(2, 16, 32, 32)` |
| 병목 | `(2, 32, 16, 16)` |
| 첫 업샘플링 뒤 스킵 이어 붙이기 | `(2, 16+16, 32, 32)` |
| 두 번째 업샘플링 뒤 스킵 이어 붙이기 | `(2, 8+8, 64, 64)` |
| `1×1` 분류 합성곱 뒤 | `(2, 1, 64, 64)` |

## 실행하고 기울기 확인하기

```python
import torch
from torch import nn


def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(),
    )


class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = double_conv(1, 8)
        self.enc2 = double_conv(8, 16)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.middle = double_conv(16, 32)
        self.up2 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec2 = double_conv(32, 16)
        self.up1 = nn.ConvTranspose2d(16, 8, kernel_size=2, stride=2)
        self.dec1 = double_conv(16, 8)
        self.head = nn.Conv2d(8, 1, kernel_size=1)

    def forward(self, images):
        height, width = images.shape[-2:]
        if min(height, width) < 4 or height % 4 or width % 4:
            raise ValueError("입력 높이와 너비는 각각 4 이상의 4의 배수여야 합니다.")

        skip1 = self.enc1(images)
        skip2 = self.enc2(self.pool(skip1))
        middle = self.middle(self.pool(skip2))
        merged2 = torch.cat((self.up2(middle), skip2), dim=1)
        decoder2 = self.dec2(merged2)
        merged1 = torch.cat((self.up1(decoder2), skip1), dim=1)
        logits = self.head(self.dec1(merged1))
        return logits, merged2, merged1


def circle_batch():
    pixels = torch.arange(64)
    rows, cols = torch.meshgrid(pixels, pixels, indexing="ij")
    center_rows = torch.tensor([22, 42])[:, None, None]
    center_cols = torch.tensor([28, 38])[:, None, None]
    radii = torch.tensor([11, 14])[:, None, None]
    distance_squared = (rows - center_rows).square() + (cols - center_cols).square()
    masks = (distance_squared <= radii.square()).unsqueeze(1).float()
    images = 0.8 * masks + 0.2 * torch.rand_like(masks)
    return images, masks


def has_gradient(gradient):
    return (
        gradient is not None
        and torch.isfinite(gradient).all().item()
        and gradient.abs().max().item() > 0
    )


if __name__ == "__main__":
    torch.manual_seed(7)
    images, masks = circle_batch()
    model = TinyUNet()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    optimizer.zero_grad()
    logits, merged2, merged1 = model(images)
    assert logits.shape == masks.shape == (2, 1, 64, 64)
    assert merged2.shape == (2, 32, 32, 32)
    assert merged1.shape == (2, 16, 64, 64)
    merged2.retain_grad()
    merged1.retain_grad()
    loss = criterion(logits, masks)
    loss.backward()
    assert has_gradient(merged2.grad[:, 16:])  # 인코더 2에서 이어진 채널
    assert has_gradient(merged1.grad[:, 8:])   # 인코더 1에서 이어진 채널
    assert has_gradient(model.enc1[0].weight.grad)
    assert has_gradient(model.enc2[0].weight.grad)
    optimizer.step()

    with torch.no_grad():
        updated_logits, _, _ = model(images)
        updated_loss = criterion(updated_logits, masks)
        predicted_masks = updated_logits.sigmoid() >= 0.5
    assert predicted_masks.shape == masks.shape
    print(f"출력 크기: {tuple(logits.shape)}")
    print(f"같은 두 이미지의 BCE: {loss.item():.4f} → {updated_loss.item():.4f}")
    print("스킵 연결 2개와 인코더 2곳의 기울기 확인 완료")
```

## 결과 해석하기

- `torch.cat((업샘플링 결과, 스킵), dim=1)`에서 스킵은 뒤쪽 채널에 들어갑니다. 역전파 후 이어 붙인 텐서의 뒤쪽 채널을 확인하면, 디코더가 그 자리로 기울기를 전달했는지 알 수 있습니다.
- `BCEWithLogitsLoss`에 로짓과 0 또는 1의 실수 마스크를 넣습니다. 손실 함수에 sigmoid 계산이 포함됩니다. 추론에서 따로 sigmoid를 적용하고 임계값을 사용하면 불리언 마스크를 얻습니다. [PyTorch BCEWithLogitsLoss 문서](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)
- 출력한 손실은 방금 파라미터를 갱신하는 데 사용한 합성 이미지 두 장에서 측정한 값입니다. 이 실습에서 확인한 것은 출력 크기와 두 스킵의 학습 경로입니다.

입력을 `model(images[:, :, :63, :])`로 바꿔 보세요. 이 제한이 없다면 어느 연결에서 높이가 어긋날지 먼저 계산해 봅니다. [스킵 연결 계산](03-skip-connections.md) · [U-Net 목차](index.md) · **다음** [6. 이해도 확인](06-quiz.md)
