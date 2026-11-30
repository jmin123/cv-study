# 5. PyTorch 실습 — 작은 Dense Block 구현하기

## 실행하고 출력 확인하기

아래 예제를 `dense_block_demo.py`로 저장하고 PyTorch가 설치된 환경에서 `python dense_block_demo.py`로 실행합니다. CPU와 임의 텐서만으로 연결 구조를 확인합니다. 실습의 검증 대상은 **출력 크기, 원래 특징의 보존, 역전파**입니다.

```python
import torch
from torch import nn


class DenseBlock(nn.Module):
    def __init__(self, in_channels, growth_rate, num_layers):
        super().__init__()
        if min(in_channels, growth_rate, num_layers) < 1:
            raise ValueError("채널 수와 층 수는 양수여야 합니다.")
        self.layers = nn.ModuleList()
        for index in range(num_layers):
            channels = in_channels + index * growth_rate
            self.layers.append(nn.Sequential(
                nn.BatchNorm2d(channels),
                nn.ReLU(),
                nn.Conv2d(channels, 4 * growth_rate, 1, bias=False),
                nn.BatchNorm2d(4 * growth_rate),
                nn.ReLU(),
                nn.Conv2d(4 * growth_rate, growth_rate, 3,
                          padding=1, bias=False),
            ))

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            new_features = layer(torch.cat(features, dim=1))
            features.append(new_features)
        return torch.cat(features, dim=1)


if __name__ == "__main__":
    torch.manual_seed(0)
    block = DenseBlock(in_channels=16, growth_rate=8, num_layers=3)
    x = torch.randn(2, 16, 8, 8, requires_grad=True)
    y = block(x)
    assert y.shape == (2, 40, 8, 8)
    torch.testing.assert_close(y[:, :16], x)

    # 새 특징만으로 손실을 만들어 학습 분기의 역전파를 검사합니다.
    y[:, 16:].square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for layer in block.layers:
        grad = layer[-1].weight.grad
        assert grad is not None and torch.isfinite(grad).all()
        assert grad.abs().sum() > 0
    print("shape, feature preservation, backward: PASS")
```

## 코드를 수식과 연결하기 { #code-and-equation }

`features`에는 입력과 각 층의 새 출력이 쌓입니다. `torch.cat(..., dim=1)`은 `(N,C,H,W)`의 C축을 이어 붙입니다. 매번 쌓인 특징 전체를 `layer`에 전달하는 부분이 식의 대괄호에 해당합니다.

`ModuleList`는 각 층을 모델의 학습 파라미터로 등록합니다. 일반 Python 리스트에만 층을 넣으면 `model.parameters()`로 관리되지 않을 수 있습니다. 마지막 `return`에서는 최초 입력도 포함해 블록 출력을 만듭니다.

## 직접 바꿔 보는 실험 { #try-it }

- `growth_rate=12`로 바꾸고 출력 검사를 `(2,52,8,8)`로 고칩니다.
- `num_layers=4`와 `growth_rate=8`을 사용하면 출력은 `(2,48,8,8)`입니다.
- `forward`의 첫 `torch.cat`에서 `dim=1`을 `dim=0`으로 바꾸면 어느 층에서 오류가 나는지 예상한 뒤 실행해 봅니다.

??? question "어느 층에서 오류가 날까요?"
    첫째 층에는 `x₀`만 있어 이어 붙일 대상이 하나입니다. 둘째 층에서는 `x₀`이 16채널이고 `x₁`이 8채널입니다. 배치 축인 `dim=0`으로 이어 붙이려면 나머지 축의 크기가 모두 같아야 하므로, 이때 채널 수가 달라 오류가 납니다.

분류 성능을 평가하려면 분류기, 데이터셋 분할, 학습 반복과 평가 절차를 추가해야 합니다. 위 PASS는 블록 구현의 검사 결과이며 논문 정확도를 재현한 결과로 기록하면 안 됩니다.

[DenseNet 목차](index.md) · **이전** [4. 논문 실험](04-results.md) · **다음** [6. 이해도 확인](06-quiz.md)
