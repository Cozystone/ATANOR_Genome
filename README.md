# ATANOR Genome

**AGI를 위한 인공신경망 연구 · Artificial neural networks for general intelligence**

[English overview](docs/EN.md) · [세포의 수학](docs/architecture.md) · [연구 지도와 논문](docs/research.md) · [실험 등록](experiments/E01.md) · [원자료](results/e01)

고개를 돌리면 시야에서 사라진 사과는 여전히 그 자리에 있다. 사과를 먹었다면 고개를 되돌려도 다시 나타나지 않는다. **어떤 변화는 되돌릴 수 있고, 어떤 변화는 그렇지 않다는 것을 작은 신경망이 경험으로 배울 수 있을까?**

ATANOR Genome은 이 질문에서 출발한다. 장기 목표는 적은 계산으로 자기 행동의 결과를 예상하고, 새 경험을 쌓으며 이전 능력을 유지하는 신경망이다. 여기서 Genome은 여러 환경에서 공유할 구조와 학습 원리를 뜻한다.

> **현재 단계 · 0.1** 작은 순환 전이의 연구용 구현이다. 첫 합성 실험에서 기본형은 세 초기화 중 두 개만 기준을 충족했다. AGI, 평생학습, 실제 몸의 자율 제어는 아직 입증되지 않았다.

## ATCU는 어떻게 작동할까?

**ATCU**는 *Action-conditioned Transport and Contraction Unit*의 약자다. 행동에 따라 내부 상태를 변환하고 일부 성분의 크기를 줄이는 순환 단위다. 이 저장소에서 쓰는 연구명이며 학계의 공인 분류는 아니다.

~~~mermaid
flowchart LR
  X["첫 감각"] --> E["부호화"] --> H["내부 상태"]
  H --> Q["방향 변환"]
  A["실제로 한 행동"] --> Q
  A --> C["한 방향의 세기 조절"]
  Q --> C --> N["다음 상태"]
  N -->|다음 박자| H
  N --> D["감각 예측"] --> L["실제 감각과 비교"]
~~~

- **기본형**은 행동마다 세 벡터를 학습한다. 같은 행동은 같은 변환을 쓴다. 가중치는 학습 중 계속 바뀐다.
- **적응형**은 현재 상태에 따라 세 벡터의 방향도 달라진다. 이 유연성이 실제 학습에 도움이 되는지는 별도 문제다.
- **포함하지 않는 것**은 물건 좌표표, 정답 행동 대본, 외부 회상 저장소, 사전학습 모델이다. 첫 실험은 정해진 행동열에 따른 미래 감각 예측만 다룬다.

## 첫 결과 · E01

훈련에서 1~5번씩 움직인 뒤, 시험에서 40번 움직인 결과를 예상한다. 먼저 회전만 배운다. 다음에는 일부 정보가 사라지는 사건을 한 번씩 섞는다. 이때 예전 회전 능력도 다시 잰다.

| 모델 | 전체 계수 | 회전 학습 직후 | 추가 학습 뒤 회전 | 소실 1회 포함 | 소실 40회 | 통과한 초기화 |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 1,488 | 6.6% | 10.8% | 11.9% | 18.4% | 0/3 |
| 일반 행렬 | 1,664 | 96.8% | 99.9% | 96.9% | 99.9% | 0/3 |
| ATCU 기본형 | 624 | 97.9% | 99.7% | 98.6% | 93.9% | 2/3 |
| ATCU 적응형 | 624 | 36.6% | 59.3% | 60.6% | 98.5% | 0/3 |

숫자는 각 조건 2,048건에서 예측과 실제 감각 벡터의 각도가 30도 미만인 비율을 세 초기화에 걸쳐 평균한 값이다. 실제 공간의 각도나 행동 성공률과는 다르다.

**왜 99.9%인데도 탈락했을까?** 일반 행렬은 방향을 맞혀도 크기가 폭주했다. 기본형도 첫 초기화에서 회전의 평균제곱오차가 기준을 넘었다. 정확도, 오차, 기존 능력 유지 조건을 세 초기화 모두 만족해야 하므로 **전 모델 미달**이다. 이 세계는 선형 모델에 유리하다. GRU 일반에 대한 결론을 낼 수 없다.

[전체 판정과 한계](results/e01/README.md) · [실험 전 고정한 코드와 기준](https://github.com/Cozystone/ATANOR_Genome/tree/ea1058a)

## 직접 실행하기

Python 3.10 이상과 PyTorch를 쓴다. GPU, 학습된 가중치, 별도 데이터는 필요 없다. 저장소를 내려받은 뒤 루트에서 실행한다. 가상환경 사용을 권한다.

~~~sh
git clone https://github.com/Cozystone/ATANOR_Genome.git
cd ATANOR_Genome
python -m pip install -e .
python -m unittest discover -s tests -v
python -m experiments.world
python -m experiments.summary
~~~

위 명령은 수식과 경사를 검사하고, 세계의 기준선과 저장된 결과를 보여 준다. 아래 명령은 네 모델을 처음부터 다시 학습한다. 결과는 별도 runs 폴더로 간다.

~~~sh
python -m experiments.e01 fixed
python -m experiments.e01 adaptive
python -m experiments.e01 dense
python -m experiments.e01 gru
python -m experiments.summary runs
~~~

### 세포 하나만 사용하기

~~~python
import torch
from atcu import ATCU

cell = ATCU(actions=5, width=16)
h = torch.randn(2, 16)   # 예시용 초기 상태 두 개
a = torch.tensor([0, 3])
next_h = cell(h, a)
print(next_h.shape)      # torch.Size([2, 16])
~~~

초기 상태가 전부 0이면 이 전이만으로는 아무것도 생기지 않는다. 실제 사용 시 감각을 먼저 부호화해야 한다. [전체 예제](experiments/e01.py)에서 부호화와 예측을 확인할 수 있다.

## 연구를 따라가는 법

1. [구조](docs/architecture.md)에서 수식, 비용, 실패할 수 있는 조건을 본다.
2. [연구 지도](docs/research.md)에서 신경과학적 관찰과 공학적 가설을 구분한다.
3. [연구 기록](docs/log.md)에서 누가 어떤 실험을 했고 무엇을 기각했는지 확인한다.

각 실험은 세계의 천장과 바닥을 먼저 확인하고 기준을 고정한다. 실패한 결과도 공개한다. 코드를 바꾸면 새 실험 번호를 부여한다. 기존 측정값은 덮어쓰지 않는다.
