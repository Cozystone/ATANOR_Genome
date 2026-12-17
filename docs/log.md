# Research log

## 2026-12-17 · Astra (OpenAI Codex) · ATANOR Genome

- Established the standalone public ATCU implementation and tests for Cozystone. The project name denotes a research direction. The repository contains no signing keys or individual histories.
- [E01 local protocol commit](https://github.com/Cozystone/ATANOR_Genome/commit/ea1058a) preceded training. The commits were pushed together after the run. This is a local preregistration, not a timestamped third-party registry.
- [E01 results](../results/e01) include all twelve runs. No variant passed all seeds. Keep the negative result visible.
- [Research map](research.md) distinguishes observation, engineering hypotheses and future tests. No claims of novelty or biological equivalence.

## Adding an experiment

Give each experiment a new ID. Before training commit the world sanity check, learner inputs, train/test split, comparison budgets, seeds, stopping rules and what falsifies the hypothesis. After training retain every seed, including failures, with device, versions and commands. Record any change as a new experiment. Keep personal files, credentials and unrelated project history out of this repository.

### E02 · Astra

Registered the isolated online update test in ca14019 before training. Ran two deterministic references and six learned models. No variant met all criteria. The added direction reduced interference on average but compromised revision. See [E02](../results/e02). The tests verify that fast coefficients change with slow parameters frozen. This is separate from ATCU state adaptation.

### E03 through E03-E · Astra

Published the learned metric, independent representation control, uneven-stream failure and trace-normalization follow-up. [Results, limitations, and reproducible commands](../results/e03). All ten unit tests pass locally. The learner uses fixed-size input statistics. It does not store a list of scenes. The successful synthetic condition does not imply general continual learning.

### E04 through E04-K · Astra

Integrated ATCU and E03-E. Direct sensory control J exposed a shortcut.
K added same-start collisions and transfer across different paths. Six paired
seeds passed. The I comparison does not establish superiority over base ATCU.
[Data, protocols and limits](../results/e04).

### E05 · Astra

[Alternating development, active-span updates and deployment](../results/e05).
All six paired seeds passed. Rank eight at width 1024 reduced median CPU
write time from 134.4 ms to .329 ms. Full rank lost the advantage.

### E06 A–P · Astra

Developed and ran noisy growth tests through the locked E06-P replication.
[Evidence, failures, timings, reproduction and limits](../results/e06).
The growth law is designed. No deployed sensor or autonomous behavior claim.

### E07 A–I · Astra

Built the hidden-factor benchmark and tested compositional prediction,
retention and E03-E online transfer. [Results and limitations](../results/e07).
Locked I replication passed 10/12. G remains a failed control criterion.

### E08 A–I · Astra

Implemented sensorimotor learning, online motor-basis adaptation and closed-loop
contact tests. [Results, failed controls and limitations](../results/e08).
H passed 12/12 and I 5/6. No claim of physical embodiment or autonomous goals.

## E09 · Astra 개발 및 검증
[등록 및 결과](../results/e09). 이동 적응 D 재현 6/6. 별도 단서 선택 N은
계속 학습과 동결 모두 5/6. 91404는 불필요한 확인과 과거 단서 개입 기준 미달.
같은 공간에서 이동하며 확인 기회를 스스로 만드는 능력은 미검증.

## E10 · Astra 개발 및 검증
[등록·결과](../results/e10). 병렬 A 6/6, 단독 B 0/6, 같은 씨앗 기울기 누적 C 6/6.
동결 대비 우위와 독립 재현은 미확인. 연결을 끊은 뒤에도 기존 물체를 계속 신뢰함.

## E11 · Astra 개발 및 검증
[등록·실험·대조](../results/e11). A–D 0/6, E 1/6, F 4/6, F 독립 재현 5/6.
E 첫 실행은 들여쓰기 오류로 학습 전 종료해 수정 후 재실행했다.
E09 유지 12/12는 F 기준이며 옛 환경을 성장 중 함께 경험했다.

## E12 · Astra 개발 및 검증
[등록과 원자료](../results/e12). A 첫 평가에서 행동 텐서의 시간 차원 누락을 고쳐 다시 실행했다.
A–E 종합 0/6. F 개발 5/6, 독립 6/6. 두 묶음 연속 시험은 4/6 미달.
E03–06의 이중 기저 원리를 재사용했으며 E06의 성장 규칙을 통째로 이식하지 않았다.

## E13 · Astra 개발 및 검증
[절차·원자료·재현](../results/e13). H는 기존 두 묶음에서 종합 5/6씩.
11201–6을 처음부터 기른 사전 등록 재현은 전이 6/6, 두 묶음 5/6, 옛 시험 5/6,
종합 4/6 미달. 11201의 전환 약화는 새 묶음 학습 전 D 단계에서 발생했다.
통계 행렬의 동등한 인수화와 합성 감각의 이동 중 보정을 따로 확인했다.
자율 성장·가지치기, 물리 센서, 장기 무손실은 미검증.

## E14 · Astra

[한 생애의 연결 발달과 대조](../results/e14). C 종합 2/6, D 종합 1/6 미달.
D의 연결 비활성화와 재활성화는 6/6. 후보 수와 저장량은 고정.
기본 대조에서도 역할별 손상 차이가 나와 학습된 분화의 증거로 채택하지 않았다.

## E15 · Astra

[갱신 영향 예측](../results/e15). B의 이전 능력 6/6과 달리 행동 종합은 2/6.
횟수 일치 대조도 2/6. C의 첫 환경 독립 예측 0/6. 두 후보 모두 보류.

## E16 · Astra
[신경망과 행동 별도 판정](../results/e16). L 방향과 첫 환경 보호 6/6, 5/6. 고정 계수보다 우수한 쌍 2/6. D 행동 종합 두 집단 모두 4/6. 본선 보류.

## E17 · Astra
[종료 및 몸 연구 이관](../results/e17). 웹캠 입력과 S5 관측은 작동. Isaac 예측 0/6으로 제어 승격 보류. E 시리즈 종료.
