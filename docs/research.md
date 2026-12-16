# AGI를 위한 신경망 연구 지도

[처음으로](../README.md) · [수학](architecture.md) · [실험 기준](../experiments/E01.md)

**중심 질문**은 경험을 통해 내부 상태를 바꾸는 빠른 과정과, 미래의 경험을 더 잘 배우도록 연결을 바꾸는 느린 과정을 어떻게 함께 설계할 것인가다. 아래 논문은 연구 동기를 제공한다. ATCU가 생물학적 회로와 같다는 근거는 없다.

## 관찰에서 검증으로

| 분야 | 관찰과 선행 연구 | 우리가 반증할 가설 |
|---|---|---|
| 신경생리학 | [Turner-Evans 등](https://elifesciences.org/articles/23496)은 초파리에서 방향과 회전 속도를 함께 나타내는 신경 활동을 관찰했다. | 같은 명령을 내려도 실제 회전이 다를 때 몸의 원시 감각을 더하면 위치 예측이 나아지는가? 먹이 방향은 입력하지 않는다. |
| 인간의 공간 지각 | [인간 해마 형성체의 시각·전정 처리 연구](https://pubmed.ncbi.nlm.nih.gov/21950991/)는 두 감각의 처리 차이를 조사했다. | 시각과 몸의 단서를 따로 흐트러뜨려 하나에만 의존해도 풀리는 시험을 찾아낸다. |
| 시냅스 가소성 | [Bi와 Poo](https://pubmed.ncbi.nlm.nih.gov/9852584/)는 배양 뉴런에서 발화 시점에 따른 변화, [Xu 등](https://www.nature.com/articles/nature08389)은 생쥐에서 운동 학습과 연결의 선택적 안정화를 연구했다. | 모든 연결을 같이 굳히는 대조와, 경험에 따라 연결별 변화량을 학습하는 후보를 비교한다. 새 능력의 학습 속도도 측정한다. |
| 정보기하학 | [Ollivier](https://arxiv.org/abs/1703.00209)는 특정 조건에서 온라인 자연경사와 확장 칼만 필터의 관계를 보였다. | 과거 예측의 민감도 통계로 가중치의 변화 비용을 정하면 같은 저장량의 대조보다 간섭이 줄어드는가? |
| 지속학습 | [Dohare 등](https://www.nature.com/articles/s41586-024-07711-7)은 장기 학습에서 가소성 손실을 다뤘다. [Rosseau 등](https://proceedings.mlr.press/v306/rosseau26a.html)은 동적 등거리와 가소성 보존을 연구했다. | 가중치가 굳은 상태를 성공으로 오인하지 않도록 예전 과제와 새 과제를 같은 시점에 측정한다. |

## 국내 연구와 학습 규칙

한국전자통신연구원 최민서 연구책임자의 2021년 [AGI 실현을 위한 인공신경망 및 학습이론에 관한 기초 연구](https://scienceon.kisti.re.kr/srch/selectPORSrchReport.do?cn=TRKO202100007511)를 참고했다. 확인 범위는 ScienceON의 공개 초록과 목차다. 개별 뉴런에서 시간·공간 정보를 국소적으로 통합하는 제안과, 발화 시점에 따른 가소성 및 자연경사를 활용하는 후속 연구 방향을 구분한다. 역전파 대체가 완성됐다는 의미로 읽지 않는다.

우리도 **세포와 학습 규칙을 따로 검증**한다. 먼저 같은 역전파를 써서 세포만 비교한다. 이후 같은 세포에서 [e-prop](https://www.nature.com/articles/s41467-020-17236-y)처럼 시간에 따른 국소 흔적을 활용할 후보와 비교한다. 흔적에 필요한 메모리도 비용에 넣는다. 스파이크 방식을 채택하려면 목표 기기에서 처리량과 실제 에너지 이득이 확인되어야 한다.

## 가장 가까운 기술적 선행 연구

- [scoRNN](https://proceedings.mlr.press/v80/helfrich18a)은 Cayley 변환 기반 직교 순환망을 연구했다. [DeltaProduct](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e1ea2520fbf9cd1600b287dde67e0a3c-Abstract-Conference.html)는 일반화된 반사들의 곱으로 상태 추적을 개선했다. ATCU는 관련된 저계수 변환을 결합한 연구 후보이며 최초성은 확립되지 않았다.
- [Homomorphism Autoencoder](https://proceedings.mlr.press/v202/keurti23a.html)는 관측된 변화에서 합성 가능한 작용을 학습한다. 우리 실험은 복구되지 않는 사건을 포함하며 완전한 군 구조를 가정할 수 없다.
- [수축형 순환망](https://proceedings.mlr.press/v120/revay20a.html)의 안정성 개념과 한 상태의 길이 제한을 구별한다. 동적 방향 후보는 가까운 두 상태의 거리를 확대할 수 있다.
- [신경망 구조 탐색](https://arxiv.org/abs/1611.01578)은 후보를 만드는 연구 절차로 검토한다. 평가 세계를 탐색에 재사용하면 과적합될 수 있다. 현재 실험에 구조 탐색이나 기호 추론기는 없다.

## 연구 순서와 기각 기준

이 목록은 설계안이다. 확정된 실험 등록은 experiments 폴더에 둔다.

1. **공유 연결의 간섭**. 같은 행동 집합으로 A와 B를 구성하고 순서를 뒤집는다. 과제명 없이 감각 이력으로 구분 가능해야 한다. 구분할 수 없으면 세계부터 고친다. 이전 성능만 유지하고 새 학습이 멈춘 경우는 탈락이다.
2. **관측 교정**. 가림 후 다시 보이는 감각을 넣고 과거를 무시하는 모델, 명령만 따르는 모델과 비교한다. 같은 명령에 다른 외력을 가하고, 다른 경로로 같은 결과에 도착하게 한다. 실제로 보지 못하는 원인을 맞히도록 요구하지 않는다.
3. **행동 전이**. 같은 개체가 예측한 차이를 행동에 실제로 사용하는지 물리 시뮬레이션과 디지털 환경 양쪽에서 검증한다. 시각 단서와 자기 움직임 이력을 각각 바꾸고 실제 결과를 잰다. 별도 판독기의 높은 점수만으로는 통과시키지 않는다.
4. **효율**. 개체 하나의 지연, 최고 메모리, 실제 경험 수와 에너지를 별도 기록한다. 더 많은 계산으로만 생긴 이득은 분리한다. 모든 능력에 개별 해법을 붙이지 않는다.

## Online adaptation

[Learning synaptic plasticity](https://proceedings.mlr.press/v80/miconi18a.html) and [fast weight programming](https://proceedings.mlr.press/v139/schlag21a.html) are established research directions. [Liquid time-constant networks](https://aaai.org/papers/07657-liquid-time-constant-networks/) describe continuous-time state dynamics. A varying time constant alone does not establish a persistent change to a weight. [E02](../results/e02) explicitly tests mutable inference-time weights in a separate readout, with no claim of new biological mechanisms.
