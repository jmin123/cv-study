# 04 · Vision Transformer (ViT) — 이미지를 패치 시퀀스로 나누어 분류하기

앞선 세 단원([ResNet](../resnet/index.md), [DenseNet](../densenet/index.md), [U-Net](../unet/index.md))은 모두 작은 합성곱 필터를 이미지 위에 미끄러뜨리며 국소 특징을 쌓아 올리는 **CNN(Convolutional Neural Network)** 구조였습니다. 이번 단원에서는 합성곱을 주 연산으로 쓰지 않고, 자연어 처리(NLP)에서 널리 쓰이던 **표준 Transformer 인코더**를 이미지 분류에 그대로 적용한 **Vision Transformer(ViT)**를 살펴봅니다.

ViT의 출발점은 단순합니다. 이미지를 겹치지 않는 작은 정사각형 **패치(patch)**로 자른 뒤, 각 패치를 문장의 단어(**토큰, token**)처럼 나열해 Transformer에 입력합니다. 다만 이미지 고유의 가정(가까운 픽셀끼리 먼저 본다는 국소성 등)을 구조에 적게 넣기 때문에, **사전학습 데이터 규모가 성능에 큰 영향**을 줍니다.

원 논문은 Alexey Dosovitskiy 외 11명이 작성해 ICLR 2021에서 발표한 *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*입니다. [원 논문(arXiv)](https://arxiv.org/abs/2010.11929) · [원문 PDF](https://arxiv.org/pdf/2010.11929)

- **앞 단원에서 연결되는 개념:** [합성곱의 국소 수용 영역](../../basics/cnn.md) · [ResNet의 잔차 연결](../resnet/02-residual.md) · [CNN 세 모델의 특징 연결 비교](../../model-comparison.md)

## 학습 목표

1. 이미지를 `P×P` 패치로 분할하고 선형 투영, `[class]` 토큰, 위치 임베딩을 거쳐 시퀀스 텐서를 만드는 과정과 각 단계의 shape를 계산할 수 있습니다.
2. Self-Attention의 `Q, K, V` 연산과 Multi-Head Self-Attention의 출력 크기, 그리고 토큰 수에 대한 `O(M²)` 계산 비용을 설명할 수 있습니다.
3. Pre-LN Transformer Encoder 블록에서 [ResNet의 잔차 연결](../resnet/02-residual.md)이 어떻게 쓰이는지 비교하고, 고해상도 파인튜닝 시 2D 위치 임베딩 보간이 필요한 이유를 말할 수 있습니다.
4. 원 논문 Table 2와 Table 5의 수치를 사전학습 데이터 규모(ImageNet-1k, ImageNet-21k, JFT-300M)와 계산 비용(`TPUv3-core-days`) 조건과 함께 비판적으로 해석할 수 있습니다.
5. 작은 ViT를 PyTorch로 직접 구현하고, 패치 임베딩·어텐션 가중치 합·역전파 경로를 테스트로 검증할 수 있습니다.

## 이전보다 무엇이 좋아졌나? { #what-improved }

- **이전 방식의 한계** — 기존 CNN(예: 대규모 ResNet 기반의 [BiT-L](https://arxiv.org/abs/1912.11370))은 작은 커널로 인접 픽셀을 처리하는 구조 덕분에 데이터가 많지 않을 때도 강하지만, 멀리 떨어진 두 영역을 비교하려면 여러 층을 깊게 쌓아야 합니다. 반면 표준 Transformer를 픽셀 단위로 바로 적용하면 `224×224 = 50,176`개 픽셀 쌍의 어텐션 행렬이 지나치게 커져 계산이 어렵습니다.
- **바뀐 설계** — 입력 이미지 `(C, H, W)`를 겹치지 않는 `P×P` 패치 `N = HW / P²`개로 자르고, 각 패치를 길이 `D`의 벡터로 투영해 `[class]` 토큰과 1D 위치 임베딩을 더한 `(N+1, D)` 시퀀스를 만듭니다. 이 시퀀스를 표준 Transformer 인코더(Pre-LN + Multi-Head Self-Attention + MLP + 잔차 연결)에 통과시켜 첫 층부터 이미지 전체 패치 쌍을 직접 비교합니다.
- **확인된 개선** — 대규모 데이터셋(`JFT-300M`, 약 3억 장)으로 사전학습한 뒤 파인튜닝한 원 논문 Table 2 비교에서 `ViT-H/14`는 ImageNet Top-1 정확도 **88.55%**, CIFAR-10 **99.50%**, CIFAR-100 **94.55%**를 기록하며 대규모 CNN 기준 모델 `BiT-L(ResNet152x4)`(ImageNet **87.54%**, CIFAR-10 **99.37%**, CIFAR-100 **93.51%**)을 앞섰습니다. 이때 사전학습 연산량은 `ViT-H/14`가 **2.5k**, `ViT-L/16`(ImageNet **87.76%**)이 **0.68k** `TPUv3-core-days`로, `BiT-L`의 **9.9k**보다 적었습니다. [논문 실험 읽기](04-results.md)
- **비용과 적용 범위** — 위 우위는 **대규모 사전학습**이 전제된 결과입니다. ImageNet-1k(약 130만 장)만으로 처음부터 학습한 원 논문 Table 5 설정에서는 `ViT-B/16`이 **77.91%**, 더 큰 `ViT-L/16`이 **76.53%**로 비슷한 크기의 ResNet보다 낮았습니다. 또한 Self-Attention은 토큰 수 `M`에 대해 `O(M²)` 메모리와 연산량이 필요하므로, 패치를 잘게 자르거나 고해상도 분할([U-Net](../unet/index.md))처럼 긴 시퀀스를 다룰 때는 비용이 급격히 늘어납니다.

## 학습 목차

| 장 | 핵심 질문과 확인할 내용 |
|---|---|
| [1. 패치와 토큰 임베딩](01-patches.md) | `3×224×224` 이미지를 어떻게 `(197, 768)` 시퀀스로 바꿀까요? |
| [2. Self-Attention과 멀티헤드](02-attention.md) | `Q, K, V` 연산은 숫자로 어떻게 계산되며, 왜 비용이 `O(M²)`일까요? |
| [3. Encoder 구조와 모델 변형](03-architecture.md) | Pre-LN 블록의 잔차 연결과 `ViT-B / L / H`의 차이는 무엇일까요? |
| [4. 논문 실험과 Inductive Bias](04-results.md) | 데이터 규모가 커질 때 왜 더 큰 ViT가 역전하고, 사전학습 비용은 얼마나 줄었을까요? |
| [5. PyTorch 실습](05-lab.md) | 작은 ViT를 직접 구현해 패치 투영·어텐션 합·역전파를 어떻게 검증할까요? |
| [6. 이해도 확인과 정리](06-quiz.md) | 새로운 해상도와 패치 크기에서도 토큰 수와 파라미터를 계산할 수 있을까요? |

[1장 시작하기](01-patches.md) · [전체 로드맵](../../roadmap.md) · [학습 진행표](../../progress.md)
