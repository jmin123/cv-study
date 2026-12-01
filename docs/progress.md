# 학습 진행표

ResNet·DenseNet·U-Net에 이어 다음 학습 주제는 Vision Transformer(ViT)입니다. 공부한 부분을 직접 체크하세요. 체크 상태는 **현재 브라우저의 로컬 저장 공간**에 보관되며, GitHub 계정이나 다른 기기와 자동으로 동기화되지는 않습니다.

<div class="study-progress">
  <strong data-progress-count>0 / 26 완료</strong> <span style="float:right" data-progress-percent>0%</span>
  <div class="progress-rail"><span class="progress-fill" role="progressbar" aria-label="학습 진도" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" data-progress-bar></span></div>
  <ul class="study-checklist">
    <li><label><input type="checkbox" data-study-check="cnn"> <span><a href="../basics/cnn/">CNN의 입력·출력과 합성곱</a>을 설명할 수 있다.</span></label></li>
    <li><label><input type="checkbox" data-study-check="optimization"> <span><a href="../basics/optimization/">훈련 오류와 성능 저하 문제</a>를 구분할 수 있다.</span></label></li>
    <li><label><input type="checkbox" data-study-check="problem"> <span><a href="../papers/resnet/01-problem/">ResNet이 해결하는 문제</a>를 한 문장으로 말할 수 있다.</span></label></li>
    <li><label><input type="checkbox" data-study-check="residual"> <span><a href="../papers/resnet/02-residual/">H(x)=F(x)+x</a>를 숫자와 수식으로 설명할 수 있다.</span></label></li>
    <li><label><input type="checkbox" data-study-check="architecture"> <span><a href="../papers/resnet/03-architecture/">BasicBlock과 Bottleneck</a>의 차이를 말할 수 있다.</span></label></li>
    <li><label><input type="checkbox" data-study-check="results"> <span><a href="../papers/resnet/04-results/">논문 Table 2</a>를 정확하게 해석할 수 있다.</span></label></li>
    <li><label><input type="checkbox" data-study-check="lab"> <span><a href="../papers/resnet/05-lab/">PyTorch 블록 테스트</a>를 실행하고 결과를 확인했다.</span></label></li>
    <li><label><input type="checkbox" data-study-check="quiz"> <span><a href="../papers/resnet/06-quiz/">이해도 확인 문제</a>를 답을 보지 않고 풀었다.</span></label></li>
  </ul>
</div>

!!! info "학습 기록을 오래 보존하려면"
    체크 상태는 브라우저 데이터 삭제 시 사라질 수 있습니다. 중요한 질문과 실험 결과는 [실험 노트](experiments/index.md) 또는 별도의 Markdown 파일에 직접 적어 GitHub에 커밋하세요.

## 스스로 확인할 마지막 질문

- 다른 사람에게 ResNet을 1분 동안 설명한다면 어떤 순서로 설명할까요?
- 왜 더 깊은 plain network의 **훈련 오류**가 오히려 높아진 것일까요?
- `out += identity`를 실행하기 위한 shape 조건은 무엇일까요?

[단원 전체 정리 보러 가기](papers/resnet/07-review.md)

## DenseNet 확인 항목

<ul class="study-checklist">
  <li><label><input type="checkbox" data-study-check="densenet-concat"> 덧셈과 채널 이어 붙이기의 차이를 예제로 설명한다.</label></li>
  <li><label><input type="checkbox" data-study-check="densenet-growth"> growth rate로 층 입력과 블록 출력 채널을 계산한다.</label></li>
  <li><label><input type="checkbox" data-study-check="densenet-transition"> Bottleneck과 Transition의 역할을 구분한다.</label></li>
  <li><label><input type="checkbox" data-study-check="densenet-results"> 논문 Table 2의 오류율과 파라미터 수를 해석한다.</label></li>
  <li><label><input type="checkbox" data-study-check="densenet-lab"> 블록의 shape·특징 보존·역전파 검사를 통과했다.</label></li>
  <li><label><input type="checkbox" data-study-check="densenet-quiz"> DenseNet 확인 문제를 풀고 내 말로 요약했다.</label></li>
</ul>

[DenseNet 교재로 이동](papers/densenet/index.md)

## U-Net 확인 항목

<ul class="study-checklist">
  <li><label><input type="checkbox" data-study-check="unet-segmentation"> <span><a href="../papers/unet/01-segmentation/">픽셀별 마스크와 Dice·IoU</a>를 예제로 설명할 수 있다.</span></label></li>
  <li><label><input type="checkbox" data-study-check="unet-architecture"> <span><a href="../papers/unet/02-architecture/">인코더·디코더를 지나는 텐서의 크기</a>를 계산할 수 있다.</span></label></li>
  <li><label><input type="checkbox" data-study-check="unet-skip"> <span><a href="../papers/unet/03-skip-connections/">스킵 연결에서 공간 크기를 맞추는 이유</a>를 설명할 수 있다.</span></label></li>
  <li><label><input type="checkbox" data-study-check="unet-results"> <span><a href="../papers/unet/04-paper-results/">논문의 실험 결과</a>를 데이터셋과 평가 기준에 맞춰 읽을 수 있다.</span></label></li>
  <li><label><input type="checkbox" data-study-check="unet-lab"> <span><a href="../papers/unet/05-lab/">PyTorch 실습</a>을 실행해 출력 크기와 역전파를 확인했다.</span></label></li>
  <li><label><input type="checkbox" data-study-check="unet-quiz"> <span><a href="../papers/unet/06-quiz/">확인 문제</a>를 풀고 U-Net의 출력이 마스크로 바뀌는 과정을 설명할 수 있다.</span></label></li>
</ul>

[U-Net 교재로 이동](papers/unet/index.md)

## ViT 확인 항목

<ul class="study-checklist">
  <li><label><input type="checkbox" data-study-check="vit-patches"> <span><a href="../papers/vit/01-patches/">패치 분할, [class] 토큰, 위치 임베딩</a>의 텐서 크기를 계산할 수 있다.</span></label></li>
  <li><label><input type="checkbox" data-study-check="vit-attention"> <span><a href="../papers/vit/02-attention/">Scaled Dot-Product Self-Attention과 O(M²) 비용</a>을 설명할 수 있다.</span></label></li>
  <li><label><input type="checkbox" data-study-check="vit-architecture"> <span><a href="../papers/vit/03-architecture/">Pre-LN Encoder 블록과 2D 위치 임베딩 보간</a>을 설명할 수 있다.</span></label></li>
  <li><label><input type="checkbox" data-study-check="vit-results"> <span><a href="../papers/vit/04-results/">Table 2와 Table 5</a>를 사전학습 데이터 규모와 계산 비용 조건에 맞춰 읽을 수 있다.</span></label></li>
  <li><label><input type="checkbox" data-study-check="vit-lab"> <span><a href="../papers/vit/05-lab/">PyTorch 실습</a>에서 패치 투영 등가성, 어텐션 합, 역전파를 확인했다.</span></label></li>
  <li><label><input type="checkbox" data-study-check="vit-quiz"> <span><a href="../papers/vit/06-quiz/">이해도 확인 문제</a>를 풀고 ViT와 CNN의 귀납적 편향 차이를 말할 수 있다.</span></label></li>
</ul>

상단 진행률은 기초 개념부터 ViT까지 전체 체크 항목을 합산합니다. [ViT 교재로 이동](papers/vit/index.md)
