# 용어 관계 분류 학습

## 디렉터리 구성

```text
training/
├── train_distilbert.ipynb
├── README.md
├── scripts/
│   ├── data/         # 데이터 추출 및 학습 데이터 구성
│   └── evaluation/   # CPU 추론 및 평가
├── data/            # 원본 자료, 직접 작성한 주석, 버전별 데이터 (Git 제외)
│   ├── raw/
│   ├── annotations/
│   └── hierarchical/
├── models/          # 모델 가중치 및 설정 (Git 제외)
└── .venv/           # 로컬 CPU 평가 환경 (Git 제외)
```

## 계층형 학습 데이터

Google ML Glossary 기반 직접 작성 데이터에서 연결 여부와 관계 유형을 구분한다. `linked`는 링크 필요 여부이며, `relations`에는 연결된 용어에 한하여 구체적인 관계를 기록한다. 기존 `broader`/`narrower`는 `hypernym`/`hyponym`으로, 다른 구체적 유형이 없는 `related`는 `associated`로 바꿨다.

`data/annotations/hierarchical_review.txt`에서 미연결 사례를 직접 추가하고 일부 기존 관계를 재검토했다. 수량을 맞추기 위한 반의어 생성이나 임의로 짝을 지어 음성으로 표시하는 자동 샘플링은 사용하지 않는다. 학습 분할에서 구체적 관계를 모두 유지하고, 일반 연관어만 있는 쌍의 수를 구체적 관계가 있는 쌍의 수 이내로 줄였다. Glossary의 직접 참조가 있는 쌍을 먼저 유지한다. 기존 검증·시험 쌍은 명시적으로 수정·제외한 사례를 제외하고 유지하며 새 사례는 용어 쌍 해시로 분할한다. 역방향 쌍은 동일 분할에 있다.

새 데이터는 학습 1,694행(연결 1,204, 미연결 490), 검증 250행, 시험 256행이다. 학습용 일반 연관어는 602행이고 반의어는 38행이다. 희소 관계는 기존 노트북에서 학습 손실 가중치로 보정한다. 독립적인 라벨 검증은 남아 있으며 특히 시험 반의어 4행으로 일반화 성능을 판단하기 어렵다. 707개 용어가 포함되고 기존 739개 용어 원본 및 관계 데이터는 로컬에 보존된다.

## 사용

`data/hierarchical/colab-relations.zip`을 Colab의 `/content/`에 업로드하고 `!unzip -o -q /content/colab-relations.zip -d /content/relations`로 압축을 푼다. `train_distilbert.ipynb`의 기본 데이터 경로를 사용한다.

데이터 재생성은 프로젝트 루트에서 `python training/scripts/data/prepare_hierarchical_data.py`를 실행한다. 원본 HTML과 관계 주석을 직접 읽어 최신 학습 데이터를 구성하므로 이전 변환 데이터가 필요하지 않다. 기존 결과는 덮어쓰지 않으므로 별도로 보존한 후 실행한다.

이전 실험의 생성 데이터는 정리했다. 원본 HTML 및 WordNet ZIP, `annotations/`, 최신 `hierarchical/` 데이터로 재생성할 수 있다. 최초 데이터 추출과 이전 실험 재현 방법은 `data/README.md`를 참고한다.

## 로컬 CPU 평가

계층형 모델의 압축 파일을 `models/distilbert/`에 풀고 최신 `data/hierarchical/test.jsonl`로 CPU 평가를 실행한다. 저장된 연결 임계값 및 관계별 임계값을 적용하고 연결 여부와 세부 관계의 성능을 나누어 표시한다.

```powershell
training\.venv\Scripts\python.exe training/scripts/evaluation/benchmark_cpu.py
```

PyTorch DLL 차단 환경에서는 `training/scripts/evaluation/benchmark_numpy.py`로 같은 평가 규칙을 적용한 참조 순전파를 확인할 수 있다.

Portions of this dataset are modifications based on work created and shared by Google and used according to terms described in the [Creative Commons 4.0 Attribution License](https://creativecommons.org/licenses/by/4.0/).

원본: [Google ML Glossary 영어](https://developers.google.com/machine-learning/glossary?hl=en), [한국어](https://developers.google.com/machine-learning/glossary?hl=ko). 원문 URL 및 관계 판정 근거는 각 행에 포함된다.
