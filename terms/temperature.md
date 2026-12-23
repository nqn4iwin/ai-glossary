# Temperature

명사 · 온도

[TOC]

## 1. 사전적 정의 {#definition}

> 따뜻하고 차가운 정도. 또는 그것을 나타내는 수치.

출처: [국립국어원 한국어기초사전 — 온도](https://krdict.korean.go.kr/kor/dicSearch/SearchView?ParaWordNo=67838)

## 2. 명칭의 유래 {#etymology}

이 명칭은 통계물리학의 볼츠만 분포와 연결된다. 물리계에서 온도가 낮으면 에너지가 낮은 상태의 확률이 높아진다. 온도가 높아지면 에너지가 높은 상태도 상대적으로 선택될 가능성이 커진다.

신경망에서는 에너지 대신 모델의 점수(logit)를 반대 부호로 대응시킬 수 있다. 점수를 온도 T로 나눈 다음 소프트맥스(softmax)를 적용하면 동일한 형태의 확률 분포를 얻는다.

<math display="block" xmlns="http://www.w3.org/1998/Math/MathML">
  <mi>p</mi><mo>(</mo><mi>i</mi><mo>)</mo><mo>=</mo>
  <mfrac>
    <mrow><mi>exp</mi><mo>(</mo><msub><mi>z</mi><mi>i</mi></msub><mo>/</mo><mi>T</mi><mo>)</mo></mrow>
    <mrow><msub><mo>∑</mo><mi>j</mi></msub><mi>exp</mi><mo>(</mo><msub><mi>z</mi><mi>j</mi></msub><mo>/</mo><mi>T</mi><mo>)</mo></mrow>
  </mfrac>
</math>

여기서 z<sub>i</sub>는 후보 i의 점수이며 T는 양수인 온도 매개변수이다. 물리학과 같은 수학적 구조 때문에 Temperature라는 이름을 사용한다. 최초 명명자나 명명 시점은 확인되지 않았다.

출처: [Jurafsky & Martin, Speech and Language Processing — Large Language Models](https://web.stanford.edu/~jurafsky/slp3/ed3book_aug25.pdf#page=164), [Hinton et al., Distilling the Knowledge in a Neural Network (2015)](https://arxiv.org/abs/1503.02531)

## 3. 기술적 맥락 {#contexts}

### 3.1. LLM · 토큰 샘플링 {#sampling}

대규모 언어 모델(LLM)이 다음 토큰을 무작위로 뽑을 때 사용하는 확률 분포의 집중도를 조절하는 매개변수이다.

- T = 1: 원래 소프트맥스 분포를 사용한다.
- 0 < T < 1: 점수가 높은 토큰의 확률이 더욱 집중된다.
- T > 1: 후보 간 확률 차이가 줄어들어 다양한 토큰을 선택할 가능성이 커진다.

예를 들어 두 후보의 점수가 각각 2와 1이라면 첫 번째 후보의 확률은 T = 0.5에서 약 88%, T = 1에서 약 73%, T = 2에서 약 62%이다. 이는 두 후보만 놓고 계산한 예시이다.

출처: [Jurafsky & Martin, Speech and Language Processing — Temperature Sampling](https://web.stanford.edu/~jurafsky/slp3/ed3book_aug25.pdf#page=164)

### 3.2. 지식 증류 · Knowledge Distillation {#distillation}

교사 모델의 출력 확률을 학생 모델에 전달할 때 확률 분포를 부드럽게 만드는 매개변수이다. 높은 온도를 적용하면 정답 이외의 클래스에 부여된 상대적 확률도 더 잘 드러난다.

예를 들어 교사 모델이 고양이 이미지를 분류할 때 고양이 외에 호랑이와 자동차에 부여한 확률의 차이도 학생 모델에 학습 정보가 될 수 있다. 2015년 Hinton 등의 논문에서는 이러한 분포를 활용해 지식 증류를 수행한다.

출처: [Hinton, Vinyals & Dean, Distilling the Knowledge in a Neural Network (2015)](https://arxiv.org/abs/1503.02531)
