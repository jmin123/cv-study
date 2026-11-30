# 02 · DenseNet — 앞에서 만든 특징을 함께 사용하기

ResNet을 마쳤다면 이번에는 **연결된 특징을 어떻게 합칠 것인가**를 살펴봅니다. 학습 목표는 Dense Block의 입력 채널 수를 계산하고, 작은 블록을 구현해 이전 특징이 보존되는지 확인하는 것입니다.

논문은 Gao Huang, Zhuang Liu, Laurens van der Maaten, Kilian Q. Weinberger의 *Densely Connected Convolutional Networks*입니다. 2016년 공개되었고 CVPR 2017에서 발표되었습니다. 아래 원문 읽기는 arXiv v5 기준입니다. [논문과 원문](https://arxiv.org/abs/1608.06993)

## 학습 목차

| 순서 | 실습하거나 확인할 내용 |
|---|---|
| <a id="1-resnet"></a>[1. 연결 방식](01-connections.md) | 같은 위치의 특징을 두 방식으로 합칩니다. |
| <a id="2-growth-rate"></a>[2. Growth rate](02-growth-rate.md) | 각 층이 받는 입력과 블록 전체의 출력을 계산합니다. |
| <a id="3-dense-block-transition"></a>[3. Dense Block과 Transition](03-architecture.md) | 병목과 압축을 구분하고 DenseNet-121의 크기를 따라갑니다. |
| <a id="4"></a>[4. 논문 실험](04-results.md) | CIFAR-10과 ImageNet에서 무엇을 비교했는지 읽습니다. |
| <a id="5-pytorch"></a>[5. PyTorch 실습](05-lab.md) | 출력 크기, 입력 특징 보존, 기울기 전달을 확인합니다. |
| <a id="6"></a>[6. 이해도 확인](06-quiz.md) | 새로운 입력 크기로 계산하고 실험을 기록합니다. |

## 계산과 실습 바로가기

<a id="16"></a>[16채널 계산](02-growth-rate.md#16) · <a id="densenet-121"></a>[DenseNet-121의 출력 크기](03-architecture.md#densenet-121) · <a id="_1"></a>[실험 수치를 읽는 법](04-results.md#read-results) · <a id="_2"></a>[코드와 수식 연결](05-lab.md#code-and-equation) · <a id="_3"></a>[코드 바꿔 보기](05-lab.md#try-it) · <a id="7"></a>[마무리와 다음 실험](06-quiz.md#7)
