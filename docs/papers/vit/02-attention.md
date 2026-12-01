# 2. Self-Attention과 Multi-Head Attention

[CNN 기초](../../basics/cnn.md)에서 `3×3` 합성곱 필터는 한 번에 바로 옆 9개 위치만 살펴보았습니다. 왼쪽 끝 패치와 오른쪽 끝 패치가 서로 정보를 주고받으려면 합성곱과 풀링을 여러 층 거쳐야 합니다.

ViT가 사용하는 **Self-Attention(자기 어텐션)**은 다릅니다. 첫 번째 층에서부터 시퀀스 안의 **모든 토큰이 다른 모든 토큰과의 관련도를 직접 계산**해 정보를 모아 옵니다.

## Query, Key, Value와 Scaled Dot-Product Attention

![토큰 시퀀스 X에서 Q, K, V를 선형 투영으로 만들고, QKᵀ/√d_k와 Softmax로 (M, M) 가중치 행렬 A를 구한 뒤 V와 가중합해 출력을 만드는 Self-Attention 흐름](../../assets/vit-self-attention.png){ .study-diagram }

토큰 시퀀스 \(\mathbf{X} \in \mathbb{R}^{M \times D}\)가 들어오면(여기서 \(M = N + 1\)), 학습 가능한 세 선형 변환으로 **Query(\(\mathbf{Q}\))**, **Key(\(\mathbf{K}\))**, **Value(\(\mathbf{V}\))**를 만듭니다.

\[
\mathbf{Q} = \mathbf{X}\mathbf{W}_Q, \quad
\mathbf{K} = \mathbf{X}\mathbf{W}_K, \quad
\mathbf{V} = \mathbf{X}\mathbf{W}_V
\qquad (\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V \in \mathbb{R}^{D \times d_k})
\]

직관적으로 비유하면 다음과 같습니다.

- **Query(\(\mathbf{Q}\))**: "내가 지금 어떤 특징을 찾고 있는가?" (검색어)
- **Key(\(\mathbf{K}\))**: "각 토큰이 어떤 특징을 가지고 있다고 알리는가?" (색인표)
- **Value(\(\mathbf{V}\))**: "실제로 다른 토큰에게 넘겨줄 내용 벡터" (본문)

이제 모든 토큰의 Query와 모든 토큰의 Key를 내적해 유사도를 구하고, \(\sqrt{d_k}\)로 나눈 뒤 행(row)마다 Softmax를 취해 가중치 행렬 \(\mathbf{A} \in \mathbb{R}^{M \times M}\)을 얻습니다. 마지막으로 \(\mathbf{A}\)와 \(\mathbf{V}\)를 곱해 가중합을 계산합니다.

\[
\mathbf{A} = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right), \qquad
\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathbf{A}\mathbf{V}
\]

### 왜 \(\sqrt{d_k}\)로 나눌까?

벡터의 차원 \(d_k\)가 커지면(예: `64`), 두 벡터 성분의 곱을 `64`번 더한 내적 값의 분산도 \(d_k\)배 커집니다. 내적 값의 절댓값이 너무 커지면 Softmax 출력이 한 토큰에 거의 `1.0`, 나머지에 `0.0`으로 치우치고, 그 구간에서는 Softmax의 기울기가 매우 작아져 학습이 어려워집니다. \(\sqrt{d_k}\)로 나누어 분산을 `1` 수준으로 맞춰 주면 Softmax가 안정적인 구간에서 동작합니다.

## 작은 숫자로 직접 계산해 보기 (`M = 2`, `d_k = 2`)

토큰이 2개이고 \(d_k = 2\)인 아주 작은 예를 따라가 봅시다.

\[
\mathbf{Q} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad
\mathbf{K} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}, \quad
\mathbf{V} = \begin{bmatrix} 2 & 0 \\ 0 & 4 \end{bmatrix}
\]

1. **유사도 내적 \(\mathbf{Q}\mathbf{K}^\top\)**:
   - 1번 토큰의 Query `[1, 0]`과 두 Key의 내적: `[1×1 + 0×0, 1×1 + 0×1] = [1, 1]`
   - 2번 토큰의 Query `[0, 1]`과 두 Key의 내적: `[0×1 + 1×0, 0×1 + 1×1] = [0, 1]`
2. **스케일링 \(\mathbf{Q}\mathbf{K}^\top / \sqrt{2}\)** (`√2 ≈ 1.414`):
   - 1행: `[0.707, 0.707]`
   - 2행: `[0.000, 0.707]`
3. **행별 Softmax → 어텐션 가중치 \(\mathbf{A}\)**:
   - 1행: 두 값이 같으므로 `[0.500, 0.500]` (합 = `1.0`)
   - 2행: \(e^0 / (e^0 + e^{0.707}) \approx 0.330\), \(e^{0.707} / (e^0 + e^{0.707}) \approx 0.670\) → `[0.330, 0.670]` (합 = `1.0`)
4. **Value 가중합 \(\mathbf{A}\mathbf{V}\)**:
   - 1번 토큰 출력: `0.500 × [2, 0] + 0.500 × [0, 4] = [1.00, 2.00]`
   - 2번 토큰 출력: `0.330 × [2, 0] + 0.670 × [0, 4] = [0.66, 2.68]`

핵심은 **입력의 모양 `(2, 2)`와 출력의 모양 `(2, 2)`가 같다**는 점, 그리고 각 토큰의 출력이 **모든 토큰 Value의 가중 평균**이라는 점입니다.

## Multi-Head Self-Attention (MSA)

어텐션 헤드를 하나만 쓰면 한 가지 관점(예: 색상 유사도)으로만 패치들을 묶게 됩니다. **Multi-Head Self-Attention**은 은닉 차원 \(D\)를 \(h\)개의 헤드로 나누어 각 헤드가 차원 \(d_k = D / h\) 공간에서 독립적으로 어텐션을 계산하게 합니다.

\[
\mathrm{MSA}(\mathbf{X}) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)\,\mathbf{W}_O
\qquad (\mathbf{W}_O \in \mathbb{R}^{D \times D})
\]

`ViT-B/16`의 `D = 768`, `h = 12`를 대입하면:

- 각 헤드의 차원: \(d_k = 768 / 12 = 64\)
- 배치 크기 \(B\), 토큰 수 \(M = 197\)일 때 멀티헤드 텐서 모양 변화:
  - 입력 \(\mathbf{X}\): `(B, 197, 768)`
  - `Q, K, V` 분할 후: 각각 `(B, 12, 197, 64)`
  - 어텐션 가중치 \(\mathbf{A}\): `(B, 12, 197, 197)`
  - 가중합 \(\mathbf{A}\mathbf{V}\): `(B, 12, 197, 64)`
  - 헤드 이어 붙이기(Concat): `(B, 197, 768)`
  - 출력 투영 \(\mathbf{W}_O\) 통과 후: `(B, 197, 768)`

## 토큰 수에 따른 `O(M²)` 비용 비교

패치 크기 \(P\)를 줄이거나 입력 이미지 해상도를 높이면 패치 수 \(N = HW / P^2\)가 제곱으로 늘어나고, 어텐션 행렬 `(M, M)`의 크기는 **그것의 다시 제곱(네제곱에 가까운 증가)**으로 커집니다.

| 입력 해상도 | 패치 크기 `P` | 토큰 수 `M = N + 1` | 헤드 1개의 어텐션 행렬 원소 수 (`M²`) | `224×224, P=16` 대비 배율 |
|---|---:|---:|---:|---:|
| `224×224` | 32 | `49 + 1 = 50` | 2,500 | 약 `0.06×` |
| `224×224` | 16 | `196 + 1 = 197` | 38,809 | `1.00×` |
| `224×224` | 14 | `256 + 1 = 257` | 66,049 | 약 `1.70×` |
| `384×384` | 16 | `576 + 1 = 577` | 332,929 | 약 `8.58×` |

이 표가 바로 `ViT-B/32`가 `ViT-B/16`보다 훨씬 빠르게 학습되지만 세부 정보 손실이 생기는 이유이자, 고해상도 분할·탐지에서 표준 전역 Self-Attention의 메모리 비용이 크게 문제 되는 이유입니다.

??? question "어텐션 가중치 행렬 `A`의 크기가 `(B, 4, 17, 17)`이라면, `A.sum(dim=-1)`의 값은 무엇일까요?"
    `dim=-1`은 마지막 축(각 Query 토큰이 모든 Key 토큰에 배분한 가중치)입니다. 행마다 Softmax를 적용했으므로 모든 위치의 합은 **`1.0`**(부동소수점 오차 범위 내)이며, 결과 텐서의 모양은 `(B, 4, 17)`입니다. [PyTorch 실습](05-lab.md)에서 이 성질을 코드로 직접 검사합니다.

[ViT 목차](index.md) · **이전** [1. 패치와 토큰 임베딩](01-patches.md) · **다음** [3. Transformer Encoder와 모델 변형](03-architecture.md)
