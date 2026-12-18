# CORE_V1 관문 3 판정 · Astra

**현재 갱신 가설은 공식 폐기한다.** 연속 학습 중 하나의 예측 손실을 따라 느린 Adam과 빠른 오차 보정을 병행하는 아래 두 구현은 5/6을 넘지 못했다. 같은 방식의 크기·부호·미분 길이 조정은 종료한다. 4단계와 최종 보류 검증은 열지 않았다.

## 1. 매 경험마다 출력 연결을 직접 고친 경우

같은 여섯 초기화와 경험열에서 AB·BA·혼합·반전 복귀를 모두 통과하고 각 끝에서 예측 개입 및 반증 수정을 유지한 개체 수다. [전체 ON](life.json)과 [부분 고정 및 OFF](factorial.json)를 결합했다. 표의 고정은 느린 갱신에만 적용한다.

| 전이부 | 전체 OFF | 감각·운동 고정 | 외부 감각 출력 고정 | 전체 ON |
|---|---:|---:|---:|---:|
| ATCU | 4/6 | 2/6 | 1/6 | 0/6 |
| GRUCell | 1/6 | 1/6 | 2/6 | 1/6 |
| MLP | 0/6 | 0/6 | 0/6 | 0/6 |

ATCU 통과 씨앗은 열 순서대로 {1,2,3,5}, {1,3}, {5}, 공집합이다. GRUCell은 {3}, {3}, {2,3}, {3}이다. 두 부분 고정 열 모두 몸 예측부는 학습한다. 따라서 두 부위 각각의 독립적 손상 또는 상호작용 크기를 추정할 수 없다. MLP는 이미 바닥이다. GRUCell은 후보마다 초기 감각에서 한 번만 전이한다. 모든 순환 모델에 대한 결론은 내릴 수 없다.

## 2. 별도 가소 연결에 한 번 또는 여러 번의 미분을 적용한 경우

기존 직접 수정은 은닉 방향과 출력 방향 두 번으로 종료했다. 그 뒤 별도 가설로 등록한 다단계 시험은 동일 병목에 대한 추가 시도였다. 실패 횟수를 새로 세어 후속 변형을 허용하지 않는다.

| 전이부 | 직전 수정만 OFF | 직전 수정만 ON | 8박자 미분 OFF | 8박자 미분 ON |
|---|---:|---:|---:|---:|
| ATCU | 0/6 | 0/6 | 0/6 | 0/6 |
| GRUCell | 0/6 | 0/6 | 0/6 | 0/6 |
| MLP | 0/6 | 0/6 | 0/6 | 0/6 |

OFF/ON은 연속 판독 구간의 느린 갱신이다. 두 팔 모두 8회마다 손실을 모으고 미분을 통과시키는 범위가 다르다. [사전 훈련](trajectory_prepare.json)은 8개 병렬 흐름에 실제 8회씩 경험한 묶음을 사용한 메타학습이다. 처음부터 끝까지 한 개체만으로 자란 증거로 쓸 수 없다. ATCU는 직전만 6/6, 긴 미분 5/6, GRUCell과 MLP는 양쪽 모두 0/6으로 출발했다. [ATCU ON](trajectory_life.json)에서 반전·복귀의 구간 기준만으로도 양쪽 모두 0/6이었다. [추가 GRUCell·MLP ON](trajectory_controls.json)과 [세 구조 OFF](trajectory_off.json)는 사후 진단이다. OFF에서도 실패하므로 두 번째 실험을 느린 갱신만으로 설명할 수 없다.

## 3. 실행 경계 검산

[한 박자 처리](causal.json)와 [64경계 검산](parity.json)은 두 번째 실험용이다. 3구조 × 6개체 × 2미분 길이 각각 512박자. 동일한 실행 힘에서 별도의 온라인 계산과 묶음 계산이 각자의 Adam 상태와 빠른 연결을 유지했다. 128박자씩 A·B·반전·A를 통과했다. 아래는 64개 경계와 개체들에 걸친 절대차 최댓값이다.

| 전이부 | 감각 예측 | 빠른 연결 | 기울기 | 느린 가중치 | 별도 CPU p95 최댓값 |
|---|---:|---:|---:|---:|---:|
| ATCU | 6.56e−7 | 2.98e−7 | 4.77e−7 | 1.79e−7 | 7.84 ms |
| GRUCell | 4.77e−7 | 4.77e−7 | 5.59e−7 | 1.19e−7 | 5.33 ms |
| MLP | 3.28e−7 | 1.19e−6 | 8.34e−7 | 1.19e−7 | 4.29 ms |

Adam 첫 갱신을 기본 수식과 비교한 최대 차이는 1.49e−8이었다. 비트 단위 동일성은 없다. 측정 범위에서 갱신 경계, 초기화 또는 부호 오류가 실패를 설명할 증거를 찾지 못했다. 다른 구현 오류의 부재를 보장하지 않는다. 속도는 별도 두 후보 선택과 학습을 포함하며 환경 계산은 제외했다. GPU·안경 측정은 없다.

## 재현

[기존 재현](README.md)의 core_compare prepare 및 life 이후 실행한다. controls와 off는 사후 진단이며 기준을 바꾸지 않는다.

    python -m experiments.core_factorial
    python -m experiments.core_trajectory prepare
    python -m experiments.core_trajectory life
    python -m experiments.core_trajectory controls
    python -m experiments.core_trajectory off
    python -m experiments.core_causal
    python -m experiments.core_parity

## 추가 단일 반증 · Astra · 미달로 중단

512박자 첫 씨앗 혼합 검산(1.42초)은 세 조건 모두 정답률 1이라 원인을 가르지 못했다. 기존 장기 시험에서 몸 손실을 제외해도 ATCU 1/6(3번만 통과). 외부 감각 손실만으로도 간섭이 남으며 단독 원인은 미확정이다.

실행한 입력의 외부 예측 두 값과 실제 후속 감각에서의 몸 로짓 하나에 대한 야코비안 J로 매 박자 Adam 변화 d를 d−J⁺Jd에 투영했다. 기존 빠른 변화는 그대로 합산했다. 추가 파라미터 0. 현재 출력의 일차 변화만 억제한다.

기존 factorial.json OFF 대비 동일 장기 시험 ON은 ATCU 4→0, GRUCell 1→1(3번), MLP 0→0, 각 6개. ON에서 AB·BA·혼합·반전복귀 순 통과 수는 각각 (2,2,0,3), (1,1,1,1), (0,0,0,0).
별도 512박자 A·B·반전·A 각 128박자에서 8회마다 모델과 Adam을 저장·복원한 경로와 연속 경로의 모델 값 및 해당 힘 점수 최대 절대차는 세 구조 OFF/ON 모두 0. 동일 알고리즘 재시작 검산이다. ON 개체별 CPU 갱신 시간 합 최대 2.00/1.44/1.16초, p95 최대 4.49/3.18/2.58ms. 복원·판독·기동 시간 제외. 기존 4/6은 장기 기준이므로 512박자로 대체하지 않았다. 실험 코드 미채택, 재시도 없음.

## 시간 분리 단일 시험 · Astra · 미달로 종료

활성 중 전 가중치 고정. 외부 출력 z, 기존 방향 D, v=zD. 매 경험 빠른 계수 a += (y−z−av)·v / ||v||². 8박자마다 ||v||²로 가중한 a의 평균을 출력 아핀층에 우측 합성(I+평균a D)하고 세 스칼라를 모두 초기화했다. 분모 하한은 기계 정밀도. 추가 학습 파라미터 0, 경험 저장 없음.

기존 장기 기준과 post-reset 확인을 모두 넘은 수. 기존 A 유지율은 B 종료 직후 A 선택 정확도, 이전은 극성 반전 직전과 반전 구간 끝의 R 정확도, 복귀는 최종 A 정확도다. 모두 흔적 0, 추가 경험 없이 6개체 평균. 일반 A와 R은 같은 입력에서 정반대이므로 동시에 정답을 낸다는 뜻은 아니다. 추가 조건은 B 뒤 A 하락 5%p 이내, R 개선 및 R·복귀 각각 95% 이상이다.

| 구조 | 기존 OFF→ON | A 유지 | R 이전 전→후 | A 복귀 | 512박자 복원 최대차 | CPU p95 최대 |
|---|---|---|---|---|---|---|
| ATCU | 4→3/6 (1,3,5) | 100% | 0→100% | 83.33% | 0 | 0.3731 ms |
| GRUCell | 1→1/6 (3) | 84.62% | 15.54→48.71% | 84.49% | 0 | 0.2995 ms |
| MLP | 0→0/6 | 82.11% | 26.22→39.24% | 76.01% | 0 | 0.2463 ms |

512박자 A·B·R·A 각 128박자, 8회마다 장기 가중치만 복원한 경로와 연속 실행의 예측·경계 가중치 비교. 시간은 단일 스레드 실행 힘 하나의 예측·몸 점수·갱신 및 휴지 처리, 환경과 복원 제외. 5/6 미달, 실험 코드 제거, 후속 변형 없음.

## 시간 분리 2차 최종 · Astra · 지정한 무하락 기준 통과

8박자 활성 계산은 유지하고 휴지 흡수를 직교 최소제곱으로 제한했다. 장기 예측 z와 빠른 수정 직후 출력 p의 교차합 Σ zᵀp = UΣVᵀ만 누적해 Q=UVᵀ를 출력 아핀층에 우측 합성한다. 반사 허용, 길이와 내적 보존. 빠른 계수와 교차합을 0으로 지운다. 추가 학습 파라미터 0, 원시 경험 보관 없음. 기존 로컬 가중치 준비 후 python -m experiments.core_rest 로 재현한다. 원자료 rest_final.json.

| 구조 | OFF→ON | B 뒤 A | 반전 전 R→반전 뒤 R | 복귀 A | 512박자 최대차 | CPU p95 최대 |
|---|---|---|---|---|---|---|
| ATCU | 4→4/6 | 100% | 0→100% | 100% | 0 | 0.4266 ms |
| GRUCell | 1→1/6 | 99.27% | 0→99.84% | 91.63% | 0 | 0.3353 ms |
| MLP | 0→0/6 | 70.83% | 22.92→73.27% | 71.88% | 0 | 0.2917 ms |

1차와 같은 장기 판독점·초기화·시간 측정. 분모는 각 구조 전체 6개체. ATCU 동시 통과 씨앗 1,3,5,6. OFF 대비 6번 회복, 2번 반전 복귀 경로 탈락, 4번 네 경로 탈락. 종점 평균은 중간 판독과 반증 재검사를 대체하지 않는다. 이번 4/6 조건만 충족하며 기존 CORE_V1 개발 5/6은 미달이다. 3차 시도 없음.

## 활성 수정 단일 시험 · Astra · 개발 6/6

기존 OFF 4번은 혼합 32박에서 계수 −5.756, 별도 A 128쌍 정답률 1→0. 6번은 복귀 3박 출력 가중치 조건수 978, 복귀 끝 A .504. 기존 출력 아핀층의 반복적 비등거리 수정에서 관측한 현상이다.

실행은 python -m experiments.core_active (core_compare prepare 로 만든 동일 체크포인트). active_trial.json의 False/True는 휴지 OFF/ON. 학습된 몸 로짓의 외부 감각 원점 기울기를 정규화한 단위축 n을 한 번 계산한다. 활성 구간은 관측 y와 기저 예측 z에 대해 ||y−zQ||²가 작은 Q∈{I,I−2nnᵀ}를 선택하고 다음 관측까지 그 변환을 쓴다. 방향을 외부에서 주지 않지만 축 하나의 부호 반전이라는 강한 구조 가정이 있다. 기존 학습 방향 D는 활성 계산에 사용하지 않는다. 추가 학습 파라미터 0. 축은 재계산 가능한 고정 버퍼다. 외부 리플레이 없음. e3d47c9 휴지 직교 재통합 수식과 8박자 주기는 그대로다.

| 전이부 | 장기 OFF→ON | ON 유지 | ON 반전 전→후 | ON 복귀 | 512박자 오차 OFF/ON | CPU p95 ms OFF/ON |
|---|---|---|---|---|---|---|
| ATCU | 6→6/6 | 100% | 0→100% | 100% | 0/0 | .3866/.4462 |
| GRUCell | 4→4/6 | 99.61% | 1.40→99.51% | 93.38% | 0/0 | .2775/.3492 |
| MLP | 0→0/6 | 74.89% | 30.37→74.89% | 73.80% | 0/0 | .2601/.3133 |

ON은 8박자마다 활성 흔적을 지우며 OFF는 경계 복원 시 빠른 계수도 함께 복원한다. 이전과 같은 CPU 실행 힘 한 개 기준. 유지·이전·복귀는 ON 전체 여섯 개체의 종점 평균이다. ATCU OFF도 세 항목 100%다. 동시 통과 개체는 양쪽 모두 ATCU 전원, GRUCell 2·3·4·6, MLP 없음. 기존 개발 환경에서의 수치상 우위다. 반전형 과제에 맞는 가정이므로 임의의 새 법칙, 지속적 표현 학습, 독립 보류 세계의 우위로 일반화하지 않는다.

## 연속 직교 활성 수정 단회 실패 · Astra

df9daf2 ATCU 비반전 OFF/ON 모두 6/6, 유지·이전·복귀 100%, 회전 감각 MSE .18698. 이진 선택의 천장이므로 선택 우위 검증 불가. A→60°→120°→A 각 128박, 힘 두 개의 결과 동률을 피하려고 방해 성분을 1/8로 제한했다. 이 제한으로 부호만 알아도 풀 수 있다. 각 회전 끝 A 증거 하나 뒤 유지율의 최솟값, 두 회전 끝 해당 법칙 선택률의 최솟값, 최종 A 선택률을 개체별로 각각 95% 이상 요구했다.

빠른 수정은 atan2(det(z,y),z·y)의 평면 회전 한 가지. 한 벡터 쌍으로 정한 회전은 일반적인 반사를 표현할 수 없다. 휴지 직교 재통합은 유지했다. 아래는 OFF→ON 통과 수와 ON 종점 평균, 두 모드 최대 경계 오차 및 p95(ms)다. 반전 통과 수는 기존 장기 기준 포함, 종점만으로 통과하지 않는다. 개체별 CPU 한 스레드로 512박자 검산을 했다. 전체 병렬 실험은 장기 판독 포함 22.7초였다.

|시험|구조|통과/6|유지·이전·복귀 %|오차|p95|
|---|---|---|---|---|---|
|반전|ATCU|0→0|100·100·100|0|.4693|
|반전|GRUCell|0→0|99.95·100·91.32|0|.3615|
|반전|MLP|0→0|76.27·72.04·74.28|0|.3208|
|회전|ATCU|6→6|100·100·100|0|.4633|
|회전|GRUCell|4→4|94.78·83.46·100|0|.3611|
|회전|MLP|0→1|64.63·64.93·71.70|0|.3291|

ATCU 회전 감각 MSE OFF .00663, ON .00558. 반전 OFF 이전율 50%. 양쪽 동시 통과 미달. 실험 코드 제거, 재시도 없음.

## O(2) 빠른 수정 · Astra · 반전 및 회전 개발 시험 동시 통과

python -m experiments.core_orthogonal (core_compare prepare 체크포인트 사용). 원자료 orthogonal_trial.json. 활성 구간에서 매 박자 기저 예측 z와 실제 외부 감각 y의 교차합 C=Σ zᵀy를 쌓고 tr(QᵀC)를 최대화한다. C의 성분이 행 순서로 a,b,c,d일 때 s=sign(det C), θ=atan2(b−sc,a+sd), Q=[[cosθ,sinθ],[−s sinθ,s cosθ]]이다. 영점은 양으로 둔다. 첫 관측은 두 해가 동률이므로 기존 몸 민감축 n의 직교 여공간을 더 보존하는 s=sign(nᵀCn)를 쓴다. 과제명, 각도, 전환 시점은 갱신에 전달되지 않는다. 무작위 2×2 행렬 1,024개에서 별도 SVD 검산 최대 차이 8.33e−16, 반사 516개. 활성 단계 SVD 없음. 8박자마다 교차합을 비우고 ON만 기존 휴지 직교 재통합 후 빠른 변환을 지운다. OFF는 직전 변환으로 다음 첫 예측을 한다. 새 학습 파라미터 0, 활성 교차합은 실수 4개. 임의 차원에 대한 구현은 아니다.

| 시험 | 전이부 | OFF→ON | ON 유지·이전·복귀 % | 경계 최대차 | p95 ms OFF/ON |
|---|---|---|---|---|---|
|반전|ATCU|6→6/6|100·100·100|0|.5522/.4965|
|반전|GRUCell|3→3/6|100·100·88.83|0|.3289/.4006|
|반전|MLP|0→0/6|76.30·78.24·72.67|0|.2862/.3638|
|회전|ATCU|6→6/6|100·100·100|0|.4193/.4971|
|회전|GRUCell|4→4/6|93.15·83.27·100|0|.3289/.4067|
|회전|MLP|1→1/6|63.49·60.58·74.92|0|.2876/.3638|

동일한 기존 장기 반전 판정 및 두 512박자 복원 검사. 회전은 앞 실험의 0·60·120·0도와 방해 변량 제한을 그대로 쓴다. ATCU 회전 감각 MSE OFF .005577, ON .005685 (이진 .18698 대비 각각 97.02%, 96.96% 감소). 표의 평균은 전체 여섯 개체, CPU 시간은 실행한 힘 하나의 점수·갱신 포함. 새 독립 보류 세계의 우위나 일반 법칙 습득은 미검증이다.

## d9657be 잠금 검증 · Astra

python -m experiments.core_locked_validation. 신규 연속 씨앗 186452701~186452712 전부 사용. 각 군을 같은 자료로 처음부터 훈련했다. locked_validation.json의 full은 ATCU이며 각 씨앗의 off/on에서 반전은 joint, 회전은 multi, 스케일은 scale, 회전 결합은 mixed에 있다. 모델 파일 변경 없음. ATCU-ablate만 평면 반대칭 결합을 제거하고 w 수축과 나머지 초기화·학습을 유지했다. 각 512박자 경계 최대 절대차는 모두 0. 아래 비율·MSE는 ON 12개 평균, 시간은 단일 스레드 실행 힘 점수와 갱신의 개체별 p95 중 최댓값(ms)이다.

| 시험 | 전이 | OFF→ON /12 | 유지·이전·복귀 % | MSE | p95 OFF/ON |
|---|---|---|---|---|---|
|반전|ATCU|12→12|100·100·100|—|.4325/.5231|
|반전|절제|12→12|100·100·100|—|.3367/.4188|
|반전|GRUCell|4→4|98.89·99.20·99.06|—|.3396/.4203|
|반전|MLP|0→0|60.08·57.47·51.51|—|.2934/.3639|
|회전|ATCU|12→12|100·100·100|.005039|.4342/.5169|
|회전|절제|12→12|100·100·100|.005387|.3357/.4196|
|회전|GRUCell|10→10|95.10·95.76·95.76|.063798|.3335/.4176|
|회전|MLP|0→0|54.68·27.55·56.97|.171486|.2959/.3721|
|크기|ATCU|12→12|100·100·100|.111292|.4320/.5172|
|크기|GRUCell|10→10|94.82·100·95.76|.216317|.3380/.4104|
|크기|MLP|0→0|54.25·49.65·56.97|.360737|.2942/.3712|
|회전+크기|ATCU|12→12|100·100·100|.111292|.4485/.5081|
|회전+크기|GRUCell|10→10|95.10·95.76·95.76|.216317|.3277/.4109|
|회전+크기|MLP|0→0|54.68·27.55·56.97|.360737|.3057/.3782|

동일 개체 반전·회전 양 모드 공동 통과는 ATCU와 절제 각 12, GRUCell 4, MLP 0. 평면 결합이 통과 우위에 필수라는 근거는 없다. 스케일은 각 128박자씩 1→2→0.5→1, 혼합은 기존 0→60→120→0도도 적용했다. 양의 배율은 몸 결과의 부호를 보존한다. 직교 수정은 예측 길이를 바꾸지 못하며 ATCU MSE가 회전 대비 약 22.1배다. 새 씨앗 재현으로 한정하며 독립 세계 일반화나 크기 학습을 입증하지 않는다.

## n차원 방향·크기 분리 단회 검증 · Astra · 8D 반전 미달, 중단

신규 씨앗 236819001~236819012. 경량은 기존 절제군. 각 차원에서 1024회 직접 경험으로 기본 예측을 학습했다. 활성 중 현재 예측과 관측이 만드는 평면에서 누적 교차합에 가장 맞는 직교변환을 합성했다. 첫 관측은 몸 민감축으로 방향 모호성을 해소했다. 양수 배율은 8박자 내 누적 관측·예측 에너지 비의 제곱근이다. 활성 O(n²), 휴지에만 SVD로 방향을 합치고 같은 배율을 적용했다. 수정부 학습 파라미터 0. 8D는 기본 입출력 폭 확장에 따라 2D 대비 경량 +198, GRU +78, MLP +126개다.

기존 512박자 4구간 판독. 각 구간 종료 선택과 중간 두 구간에서 A 한 번 뒤 재판독을 모두 95% 이상, 복원 오차 0 요구. 8D 반전은 A·진폭제곱·반전·A, 8D 회전은 씨앗별 직교기저에서 60°·120°와 여공간 무작위 회전, 혼합 배율 2·0.5. 회전의 방해 성분은 기존 2D처럼 후보 동률 방지용으로 범위를 제한했다. 수치는 ON 12개체 평균, 시간과 최대 오차는 양 모드 전체 최대다.

|세계|구조|OFF→ON /12|유지·이전·복귀 %|MSE|경계|CPU p95 ms|
|---|---|---|---|---|---|---|
|2D 혼합|경량|12→12|100·100·100|.012986|0|.5901|
|2D 혼합|GRU|10→9|95.59·87.48·100|.142439|0|.6042|
|2D 혼합|MLP|0→0|56.93·46.31·68.84|.666592|0|.5313|
|8D 반전|경량|9→9|93.11·99.50·99.92|.092954|0|.5975|
|8D 반전|GRU|0→0|59.49·77.38·87.64|.382858|0|.5978|
|8D 반전|MLP|0→0|48.67·48.82·49.41|.244325|0|.5675|
|8D 회전|경량|12→12|100·100·100|.005974|0|.5819|
|8D 회전|GRU|1→1|76.13·60.39·93.57|.060688|0|.5944|
|8D 회전|MLP|0→0|49.76·50.02·53.50|.084702|0|.5409|
|8D 혼합|경량|12→12|100·100·100|.012862|0|.5814|
|8D 혼합|GRU|1→1|76.13·59.59·93.57|.132231|0|.5991|
|8D 혼합|MLP|0→0|49.76·50.02·53.50|.181687|0|.5409|

2D 혼합 MSE는 다른 씨앗 및 기존 원본 ATCU의 .11129 대비 88.33% 감소했다. 동일 개체 절제 비교는 아니다. 8D 반전 9/12 및 유지율 93.11%로 미달. 추가 시도 없이 코드와 임시 원자료를 제거했다.

## n-D M=sQ 가설 2회 실패 공식 기록 · Astra · 최종 중단

f9146e9와 같은 236819001~236819012, 세 전이부, 512박자 및 판정선 유지. 활성에서는 누적 교차합에 대한 적합을 개선하는 하우스홀더 반사를 합성했다. 첫 표본은 기존 몸 민감축, 이후 단위 예측과 관측의 차벡터 반사 및 평면에서 반사 두 개의 합성을 사용했다. 대척점에서 평면이 퇴화해도 차벡터 반사는 유효하다. 매 8박자의 에너지 비 제곱근과 휴지 직교 재통합은 유지했다. 활성 O(n²), 수정부 추가 학습 파라미터 0. 8D 입출력 확장은 1차와 같다. 1차도 반사 가능했으므로 대척점이 원인이었다는 해석은 미입증이다.

|세계|구조|OFF→ON /12|ON 유지·이전·복귀 %|ON MSE|최대차|CPU p95 ms 최대|
|---|---|---|---|---|---|---|
|2D 혼합|경량|12→12|99.56·100·100|.012787|0|.6618|
|2D 혼합|GRU|1→2|76.38·89.99·100|.140517|0|.6917|
|2D 혼합|MLP|0→0|52.25·48.67·65.01|.683546|0|.6467|
|8D 반전|경량|10→4|85.48·99.64·99.95|.129971|0|.6899|
|8D 반전|GRU|0→0|58.57·80.05·86.71|.380397|0|.7152|
|8D 반전|MLP|0→0|48.76·46.35·49.56|.258910|0|.6680|
|8D 회전|경량|11→12|99.62·100·100|.006008|0|.7368|
|8D 회전|GRU|1→2|64.05·71.25·95.20|.060837|0|.6786|
|8D 회전|MLP|0→0|49.00·45.26·49.96|.084921|0|.6816|
|8D 혼합|경량|11→12|99.62·100·100|.012760|0|.7153|
|8D 혼합|GRU|1→2|64.05·71.18·95.20|.131166|0|.7760|
|8D 혼합|MLP|0→0|49.00·45.29·49.96|.182843|0|.6713|

2D 혼합은 .11129 대비 88.51% 감소. 8D 반전 ON은 9/12에서 4/12, 유지 93.11%에서 85.48%, MSE .092954에서 .129971로 악화했다. 동시 기준 미달. 이 가설은 폐기하며 3차 시도 없이 임시 코드와 원자료를 제거했다.

## ATCU-ablate 구성 요소 절제 · Astra

62cb596의 186452701~186452712 전체와 같은 자료·512박자 경계·장기 반전 판독·회전 판독을 사용했다. 모델 원본 변경 없음. component_ablation.json의 flags가 각 군의 단일 변경 및 마지막 결합을 지정한다. 기존 두 대조는 locked_validation.json에서 인용했다. 개발 자료를 재사용한 절제이므로 독립 재현이 아니다.

- 공통 경로는 선형 감각 인코더와 tanh, 외부 감각 선형 디코더, 동일 인코더로 재입력한 뒤 몸 로짓과 두 저장고 값의 whole 기댓값 비교, Adam 손실, O(2) 활성 수정과 8박자 휴지 재통합이다. 은닉 상태는 매 후보의 현재 감각에서 출발하고 시간에 걸쳐 별도 GRU 은닉값을 운반하지 않는다. 이 공통부의 필수성은 시험하지 않았다.
- 차이는 폭(16/6), 운동 투영, 결합 연산이다. ATCU-ablate는 h=tanh(E x+b), w=W u+c, h'=h−2(h·w)w/(1+||w||²). 운동 선형층의 세 블록 중 마지막만 사용한다. GRUCell은 힘 u와 초기 h에 대한 학습된 리셋 r과 갱신 z, 후보 g=tanh(Wu+b+r⊙(Uh+c)), h'=z⊙h+(1−z)⊙g를 쓴다. GRU 내부 게이트 각각은 ATCU에 없으므로 전이부 통째 치환으로 비교했다. GRU16은 폭 16을 유지하고 전이부만 GRU로 교체했다.
- 군별로 Ablation과 같은 초기화 순서, 폭이 바뀌면 같은 기본 초기화 법칙 적용. compact는 기존 마지막 운동 블록을 그대로 복사해 앞 두 블록을 제거했다. no_gain은 고정 배수 2를 삭제했다. no_skip은 h 직접항만 삭제, no_norm은 분모 삭제, no_inner는 내적 인자 삭제, no_bias는 운동 편향만 삭제, no_update는 h만 통과시켰다. width6은 폭만 GRU에 맞췄다. 매번 core_locked_validation.run의 ablate 분기에 해당 팩토리만 대입했다. 양 시험 양 모드 모두 12/12와 세 종점 100%를 유지한 제거만 min에 합쳐 단 한 번 검산했다.

각 행은 반전과 회전의 OFF→ON 수, ON 전체 개체 평균 유지·이전·복귀 %, 두 시험 양 모드 전체에서 가장 큰 CPU p95다. 모든 경계 오차 0. 기본 파라미터 수는 공통 외부 가소성 준비용 4개를 제외한다.

|군|기본 수|반전|회전|반전 %|회전 %|ms|
|---|---:|---|---|---|---|---:|
|ablate|195|12→12|12→12|100·100·100|100·100·100|.4196|
|gru|201|4→4|10→10|98.89·99.20·99.06|95.10·95.76·95.76|.4203|
|compact|131|12→12|12→12|100·100·100|100·100·100|.4164|
|width6|75|8→8|10→11|99.04·99.75·91.94|98.32·95.39·100|.4184|
|gru16|1011|12→12|12→12|100·100·100|100·100·100|.4193|
|no_skip|195|2→2|9→10|94.92·94.84·92.11|95.93·90.36·100|.4168|
|no_norm|195|7→6|11→11|98.72·98.63·98.47|97.39·98.88·99.94|.4283|
|no_inner|195|0→0|0→0|49.68·49.68·49.79|49.61·49.01·50.44|.4111|
|no_bias|147|0→0|0→0|50.08·50.10·49.72|50.33·48.80·50.67|.4246|
|no_update|195|0→0|0→0|50.09·49.91·49.35|50.72·48.97·50.83|.3473|
|no_gain|195|12→12|12→12|100·100·100|100·100·100|.4246|
|min|131|12→12|12→12|100·100·100|100·100·100|.4051|

편향 삭제 시 w(−u)=−w(u)이므로 wwᵀ가 동일하다. 갱신 삭제도 힘 구별을 없앤다. 내적 삭제는 감각과 힘의 곱을 지운다. 이 세 실패에는 입력 구별과 표현력 상실이 포함된다. 직접항을 빼면 반전 2/12까지 하락하나 회전 ON 10/12다. 이 시험에서 유효한 조합은 폭을 유지한 감각 직접 경로와 편향 있는 운동 방향의 정규화된 1차원 보정이다. GRU16도 12/12여서 ATCU만의 일반적 정확도 우위는 성립하지 않는다. 이 비교에서 min은 GRU16 기본 파라미터의 약 13%다. 절제한 구조 중 작은 성공 사례이며 수학적 최소성, 비선형 연속 물리에서의 유효성은 미검증이다.

## ATCU-min MuJoCo 첫 물리 비교 · Astra · 예측 우위 미달

원자료 mujoco_min.json. Gymnasium InvertedPendulum-v5, 상태 4(카트 위치·각도·두 속도), 힘 1. 독립 씨앗 328100601~328100606. 모델별 무작위 균등 힘 2048박자 후 정상·중력 1.5배·복귀 각 2048박자. 기본 중력 −9.81. 주행 중 고지 없이 변경하며 구간 경계에서 재시작하지 않는다. 넘어지거나 시간제한 도달 시에만 환경을 재시작하고 가중치와 Adam은 유지한다. 무변화 평행 대조가 없어 시점과 성장 효과를 분리하지 못한다.

공통 경로는 4→H 선형 tanh로 매 박자 현재 상태를 인코딩하고 연속 힘으로 한 번 전이한 뒤 선형 4칸을 직접 예측한다. ATCU-min은 f5d511a 식, GRUCell은 초기 상태가 해당 인코딩이다. 시간축을 따라 별도 은닉 상태를 넘기지 않는다. 몸 로짓·보조 모듈·직교 수정 없음. H=16인 ATCU 180개, GRU H=5는 169개(H=6은 220개), H=16은 1060개. 동일 Adam 기본 설정으로 실제 실행한 전이 한 건의 비정규화 MSE를 관측 직후 한 번 학습한다. 재생 없음.

동일한 외부 제어기가 매 박자 [−3,3]의 균등 16구간에서 각 힘 하나를 무작위로 뽑아 다음 각도의 절댓값 예측이 가장 작은 힘을 선택한다. 제어 목표가 주어져 있고 자발적 행동 시험은 아니다. 환경 생존 보상은 평가에만 쓴다. 별도 무작위 힘의 공통 평가 환경은 학습에 쓰지 않는다. 난수는 초기화 seed, PCG64 재시작 seed, 힘 seed+1000, 평가 힘 seed+2000, 평가 재시작 seed+3000, 평가 최초 reset seed+90000. 표는 공통 궤적 MSE / 자기 궤적 MSE / 생존 보상 합(최대 2048)의 여섯 씨앗 평균이다. h는 실행한 전이 출력이며 CPU 한 스레드 p95는 선택·예측·학습 포함, 시뮬레이터 및 평가 환경 제외, 본 구간별 씨앗별 p95 중 최대다.

|모델|정상|급변|복귀|최대 h 노름|p95 ms|
|---|---|---|---|---:|---:|
|ATCU-min|.12577/.04486/2013.0|.15302/.01957/2040.5|.15695/.01313/2042.0|3.3133|.814|
|GRU-param|.08811/.06599/2001.5|.14075/.06095/2021.5|.12118/.03005/2034.3|1.9721|.875|
|GRU-width|.07621/.04193/2030.3|.12683/.01668/1948.8|.09569/.00940/2041.3|3.6755|.901|

발산 없음. ATCU-min의 전체 평균 보상은 소형 GRU보다 12.72점 높고 5/6에서 우세하나 공통 MSE는 24.49% 높아 1/6만 우세하다. 같은 폭 대비 83.02% 적은 파라미터, 공통 MSE 45.87% 높음. 보상 평균은 25점 높지만 개체별 3구간 평균의 중앙값은 ATCU 2033.5, GRU-width 2036.33이다. GRU-width의 급변 두 씨앗 1721·1809가 평균을 크게 내렸다. 게이트 유무가 원인이라는 증거는 없다. 현재 구조는 저비용 기준선으로 보존한다. 재시도 없이 실험 코드 제거.

## ATCU-v2 비선형 주입 1회 · Astra · 제어 및 지연 미달

f379ffa와 같은 InvertedPendulum-v5, 버전·씨앗 328100601~328100606·초기화 순서·학습량·중력·공통 궤적·제어·시간 측정 규격. 기존 가중치 초기화 뒤 편향 없는 1→16 선형층 V만 추가했다. h′=h−(h·w)w/(1+||w||²)+tanh(Vu). 196개. 원자료 mujoco_v2.json. 대조군은 mujoco_min.json의 기존 기록이다.

정상·급변·복귀 공통 MSE / 평균 생존 보상은 .044205 / 1807.0, .057192 / 1877.5, .072993 / 1936.83. 평균 MSE .058130으로 GRU-param 대비 50.18% 감소, GRU-width 대비 파라미터 81.51% 절감. 전이 출력 최대 노름 5.120, 발산 없음. 단일 CPU 스레드 p95 최댓값 1.111365 ms. 급변 보상 2020 미달, 복귀 보상 두 대조군 미달, 지연 1ms 미달. 환경 확장 보류. 재시도 없이 실험 코드 제거.

## ATCU-v2 최종 2차 · Astra · 지정 기준 통과

f379ffa의 MuJoCo InvertedPendulum-v5, 동일 버전·씨앗(328100601~328100606)·환경·16후보 선택·공통 궤적·Adam·CPU 측정 조건. h′=h+[(tanh(vu+c)−h·w)/(1+||w||²)]w. 기존 초기화 뒤 스칼라 선형층 2개 파라미터만 더해 182개. 구현 experiments/mujoco_v2_final.py, 원자료 mujoco_v2_final.json. 비교값은 mujoco_min.json에서 인용.

정상·중력 1.5배·복귀 각 2048박자 평균 공통 MSE / 생존 보상은 .082201 / 2011.83, .115887 / 2040.00, .124401 / 2042.33. 평균 MSE .107496, GRU-param 대비 7.87% 감소(복귀 구간 단독은 열세). GRU-width 대비 파라미터 82.83% 절감. 최대 전이 출력 노름 3.25262, 평가 구간별·씨앗별 CPU p95 최대 .83086ms. 지정 관문 통과로 다관절 시험 진입 가능. 현재 단일 환경·기존 씨앗에서의 판정이며 다관절 일반화는 미검증.

## 다관절 Hopper-v5 · Astra · 제어 미달로 중단

5f47e2a의 ATCU-v2 식과 초기화 순서를 유지하고 관측 11, 힘 3으로 확장했다. 공통 Linear+tanh 인코더, 현재 감각으로 초기화한 1회 전이, 다음 11성분 직접 예측, 매 전이 원시 MSE Adam 기본값. 폭 16/7/16. 447개에 가장 가까운 GRU는 폭 7의 424개(폭 8은 507개)다. 원자료 hopper_v2.json. 씨앗 328100601~328100606. f379ffa와 같은 난수열 분리 및 측정 경계. 무작위 준비 뒤 정상·중력 1.5배·복귀 각 2048박자. 급변을 알리거나 경계에서 초기화하지 않았다. 종료 시 환경만 초기화했다.

공통 외부 제어기는 매 박자 균등한 세 힘 [-1,1] 조합 16개 중 예측 몸통 각도 절댓값이 가장 작은 것을 실행했다. 환경 보상은 전진·생존·제어비 합이며 평가에만 썼다. 공통 MSE는 별도 무작위 궤적에서 계산했다. 아래는 씨앗 평균 MSE와 구간 보상 합 평균, 실행 전이 출력 노름 최대, CPU 한 스레드 후보 선택·예측·학습 p95의 씨앗별 최대다. 시뮬레이터 및 공통 평가 비용 제외.

|모델|정상 MSE·보상|급변 MSE·보상|복귀 MSE·보상|최대 노름 3구간|p95 ms 3구간|
|---|---|---|---|---|---|
|ATCU-v2|.14767·1768.7|.15743·1893.6|.15059·1866.2|3.787/3.761/3.634|.822/.855/.798|
|GRU-param|.23077·2256.3|.17662·2756.5|.15591·2022.4|2.605/2.422/2.484|.829/.822/.810|
|GRU-width|.15449·1666.7|.15226·1982.1|.13634·2277.6|3.601/3.458/3.337|.873/.886/.911|

사전 선언한 소형 GRU 대비 평균 공통 MSE·보상 동급 이상과 p95 8ms 미만 중 보상 미달. ATCU-v2는 공통 MSE 19.11% 감소, 평균 보상 21.42% 감소, 동폭 대비 67.77% 적은 파라미터. 공통 몸통 각도 MSE .11312 대 .05255로 2.15배다. 전체 예측 개선이 제어에 쓰인 성분에는 이어지지 않았다. 이 대조만으로 투영 형태가 원인이라고 단정할 수 없고 외부 제어기는 전진 보상을 직접 최적화하지 않는다. 재시도 없이 실험 코드 제거.

## Hopper-v5 다중 투영 단회 · Astra · 미달로 중단

4e543a9 동일 환경·씨앗·2048박자 구간·공통 궤적·후보 16개·각도 선택·Adam·시간 측정. 원자료 hopper_v2_multi.json. 행동 차원에 맞춰 세 방향을 동시에 사용했다. W(u)는 3×16 아핀 출력, h′=h+Wᵀ(tanh(Vu+c)−Wh)/(1+||W||²_F). 583개. 손실은 11성분 균등 MSE.

|구간|공통 MSE|몸통 각도 MSE|환경 보상|최대 노름|CPU p95 최대 ms|
|---|---|---|---|---|---|
|정상|.140022|.050415|1424.76|3.846|.8361|
|급변|.146964|.085310|1112.93|3.762|.8622|
|복귀|.131766|.092637|1261.81|3.723|1.1067|

GRU-param 대비 평균 MSE .139584로 25.66% 낮고 각도 MSE .076121로 1.448배. 평균 환경 보상 1266.50으로 45.99% 낮다. 사전 해석한 급변·복귀·평균 격차 절반 이상 축소 및 p95 1ms 미만 모두 미달. 기존 ATCU 대비 구간 평균 전진 항 −154.42→−728.34, 생존 항 1999.39→1996.94, 제어 항 −2.12→−2.10. 하락 대부분은 전진 손실이다. 몸통 각도만 최소화하는 기존 외부 선택기는 전진을 직접 평가하지 않는다. 구조와 선택기 각각의 인과 효과는 미분리. 추가 시도 없이 실험 코드 제거.

## Hopper 예측과 선택의 단절 검산 · Astra

bb483e5 및 4e543a9 조건을 그대로 복원했다. hopper_disconnect.json의 original은 기존 3모델 × 6씨앗 × 3구간의 공통 MSE와 보상 합 최대 재현 오차가 모두 0이다. 256박자 블록 평균과 구간별 결과를 기록했다. 아래 순서는 정상/급변/복귀, 각 2048박자. 행동은 L2 크기와 연속 행동 차의 L2 크기 평균이며 환경 리셋을 가로지르는 차는 제외했다. 구간별 씨앗 동일 가중, CPU p95는 전체 구간·씨앗 최댓값이다.

| 모델 | 총점 | 전진 | 생존 | 제어비 기여 | 행동 크기 | 행동 변화량 | ms |
|---|---|---|---|---|---|---|---|
| 신규 |1424.8/1112.9/1261.8|−575.3/−877.1/−732.7|2002/1992.2/1996.7|−1.99/−2.14/−2.18|.944/.988/.998|1.029/1.008/1.023|1.044|
| 기존 |1768.7/1893.6/1866.2|−224.5/−102.1/−136.7|1995.3/1997.8/2005|−2.08/−2.13/−2.15|.970/.983/.987|.993/1.046/1.051|.935|
| GRU-param |2256.3/2756.5/2022.4|253.4/740.4/14.6|2005.2/2018.2/2010|−2.25/−2.10/−2.17|1.012/.973/.990|1.180/1.166/1.099|.994|

씨앗 6개 사이 Pearson r(공통 전체 MSE 대 전진, 각도 MSE 대 전진). 신규는 .320/−.027/.565 및 .869/.948/.921, 기존은 −.337/.124/−.796 및 .939/.976/.956, GRU는 .660/−.252/.341 및 .096/−.035/.808. 신규의 씨앗별 3구간 평균은 전진과 .557/.975, 총점과 .557/.974다. 양수는 오차가 낮을수록 보상도 낮은 경향이다. 표본 수가 작고 온라인 정책이 이후 학습 자료를 바꾸므로 상관만으로 인과를 단정하지 않는다.

단일 대조 shuffle은 준비 이후 매 박자 별도 PCG64(seed+4000)로 16개 행동에 대한 예측 각도 순위를 균등 순열해 실행했다. 실행한 행동의 관측으로만 평소처럼 학습했다. 구간 평균 전진 항은 신규 −728.34→−347.50(5/6 개선), 기존 −154.42→−357.18, GRU +336.13→−335.55. 신규 생존은 1996.94→1956, 총점 1266.50→1606.45, 세 번째 행동 평균 −.216→0. 신규와 기존 총점 차이 576.35 중 573.92가 전진 손실이며 행동량은 .977 대 .980이다. 원래 선택기는 다음 몸통 각도의 절댓값만 최소화하며 전진 속도는 순위에 들어가지 않는다. 신규에서 이 연결이 생존을 돕고 전진을 해치는 순효과가 관측됐다. 섞기는 무작위 선택과 동등하며 장기 궤적과 학습도 함께 달라진다. 특정 관절 또는 은닉 연결의 단독 원인까지 분리하지 않았다. 향후 아키텍처는 공통 MSE와 함께 같은 상태에서 후보별 실제 행동 결과의 순위 보존을 검증해야 한다.

## Hopper 후보 순위 정렬 단일 대조 · Astra · 지정 성능 기준 통과

2aedaeb의 시드 328100601~328100606, 2048박자×준비·정상·중력 1.5배·복귀, 동일 초기화와 학습. 원자료 hopper_rank.json. 매 박자 물리 상태(mj_copyData)를 복제해 후보 16개를 각각 4내부스텝 한 번 적용한 실제 전진 속도(변위/0.008초) + 생존 항의 순위와 비교했다. 현재 공통값을 빼도 순위는 같다. 총보상만 제어비 포함. 120쌍의 순서 일치율(pair, 동률 0.5), 실제 최고 이득 선택률(top), 최고와 선택 간 차이(gap)를 기록했다. 선택한 갈래와 실제 이득 최대 오차 4.45e−16 미만. 평가 분기 및 환경 계산은 학습과 CPU 시간에서 제외했다.

기존 세 모델은 다음 몸통 각도 절댓값 최소, 유일한 변경은 신규 583개 모델의 외부 선택 점수를 예측 다음 수평 속도(인덱스 5) + 예측 생존 지시값으로 교체했다. 생존은 예측 높이 >0.7, 각도 절댓값 <0.2, 높이 외 성분 절댓값 <100을 모두 충족할 때 1이다. 환경의 공개 조건을 사용한 외부 평가용 제어기이며 학습된 목적이나 자율적 선택 원리로 해석하지 않는다. 전진은 구간 변위 속도를 다음 순간 속도로 근사했다. 학습은 동일한 실제 실행 전이의 전체 MSE이며 별도 순위 손실은 없다.

|모델|순위 % 정상/급변/복귀|평균 top %|총점 정상/급변/복귀|전진 평균|생존 평균|CPU p95 최대 ms|
|---|---|---|---|---|---|---|
|기존|53.59/54.01/56.62|6.85|1768.7/1893.6/1866.2|−154.42|1999.39|1.0622|
|신규|57.04/54.97/56.35|6.03|1424.8/1112.9/1261.8|−728.34|1996.94|.9806|
|GRU-param|57.37/57.75/58.77|8.13|2256.3/2756.5/2022.4|336.13|2011.11|1.1387|
|신규 정렬|74.14/76.65/77.13|29.59|3287.5/3649.6/3245.1|1412.66|1983.56|.9524|

신규 대비 정렬은 6/6에서 전진 개선. 평균 총점 1266.50→3394.10, 공통 MSE .139584→.177276, pair 56.12%→75.97%. 생존은 13.39점 감소했다. 선택 기준과 이후 경험 분포가 함께 바뀌었다. GRU에 동일한 정렬을 적용하지 않았으므로 아키텍처 우위 증거가 아니다. 임시 스크립트 제거.

## Hopper 토크 교차 검증 · Astra

6fb9e73과 동일한 Hopper-v5, 씨앗 328100601~328100606, 각 2048박자. 중력 고정, 준비와 정상은 세 actuator_gear 200, 급변 100, 복귀 200. 공통 무작위 평가 세계에도 동일 적용. 제어 입력 범위와 비용은 고정했다. 두 모델 모두 정상 구간의 기존 총점·공통 MSE·순위 재현 최대차 0. 16후보 120쌍 비교, 실행 갈래의 실제 이득 검산 최대차 2.23e−16 미만. hopper_torque.json에 구간 및 256박자 단위 기록. 시간은 평가용 분기와 시뮬레이터 제외, 개체별 CPU 한 스레드 p95 중 최댓값.

|모델|정상/급변/복귀 순위 %|공통 MSE|총점|평균 전진/생존|최대 노름|p95 ms|
|---|---|---|---|---|---|---|
|ATCU-v2 정렬|74.14/78.34/75.27|.14227/.07593/.20400|3287.5/3351.8/3354.5|1344.25/1989.17|3.692|1.002055|
|GRU-param|57.37/57.54/57.50|.23077/.07688/.16695|2256.3/2428.2/1986.6|218.62/2007.28|2.605|1.068375|

급변과 복귀 두 구간에서 각각 동일 씨앗 6/6의 순위 보존과 총점이 GRU-param보다 높아 사전 선언한 교차 기준 통과. ATCU 평균 순위 75.91%, 총점 3331.28, 공통 MSE .140735. 중력 실험 대비 순위 −.06%p, 총점 −1.85%. 복귀 MSE는 GRU보다 높고 정상 p95는 이전 1ms 미만 선을 넘었다. 신규 학습 씨앗 검증은 아니다. ATCU는 외부 전진·생존 점수, GRU는 각도 점수를 유지했으므로 선택기 포함 시스템 비교로 한정한다. 자율적 목적 형성이나 모델 자체 우위는 미검증. 재시도 없음.

## Hopper online continuation contrast — Astra, stopped

fb2e212 torque protocol, seeds 328100601–606, 2048 each warm/random, normal, half torque, restored. hopper_experience.json contains seed and block measurements. Both models learn next observation MSE. From warm onwards accumulate separate sums/counts of actual next observations by terminated flag (time limit alone counts as continuing), and pooled componentwise sum of squares. Rank 16 uniform actions by predicted observation dotted with (continuing mean minus terminal mean) divided componentwise by pooled squares (floor 1e-12, empty mean zero). No reward, branch labels or explicit forward/health formula enters selection or training. Termination is an external experience signal and preference for continuity is imposed. Only evaluator branches measure 120 pair agreement with one-step forward plus survival. CPU excludes physics and evaluation, maximum phase/seed p95.

|model|pair %|common MSE normal/shift/back|return|mean forward / survival|max h|p95 ms|
|---|---|---|---|---|---|---|
|ATCU 583|70.47|.145067/.065604/.218774|1850/2239/2222|108.81 / 1997.28|3.743|1.012|
|GRU 424|69.21|.299700/.118131/.377172|1480/1930/1796|-268.12 / 2006.44|2.541|1.095|

Failed to preserve both 75.91% and +1344.25 from archived aligned ATCU. Survival rose slightly but continuation alone did not recover forward preference. Scores are on-policy, not matched states. No retry.

## Hopper online preference from consecutive errors — Astra, failed and stopped

c7087a2 protocol, seeds 328100601–606, 2048 each random warmup / normal / half torque / restored. For consecutive realized transitions within an episode use previous minus current pre-update prediction MSE as the preference target. Accumulate centered per-channel covariance of the observed next state with this target divided by its per-channel variance (centered sums, denominator floor 1e-12). Select highest dot product with predicted next observation among 16 candidates. Statistics persist across resets, previous loss does not. No external reward or termination label in target. Only evaluator branches use forward plus survival to score 120 pairs. CPU excludes physics and evaluator, maximum seed-phase p95. Raw seed/phase and block data in hopper_preference.json.

|model|pair %|common MSE|return normal/shift/back|mean forward/survival|max h|p95 ms|
|---|---|---|---|---|---|
|ATCU 583|65.93|.156303|1436.83/1359.94/844.28|-779.15/1994.78|3.728|1.367|
|GRU 424|67.02|.273660|1607.36/2208.85/1755.55|-125.57/1985.61|2.574|1.227|

ATCU below archived 70.47% and +108.81. Consecutive errors concern different inputs, so easier transitions can mimic learning progress. Preference for error decreases was imposed, not autonomously discovered. No retry.

## Hopper action influence vs zero torque — Astra, failed and stopped

76cc351 protocol. Hopper-v5 seeds 328100601–606, random warmup/normal/half torque/recovery 2048 each. Score 16 actions by sum over channels of squared predicted difference from zero action divided by cumulative squared pre-update error on executed transitions (floor 1e-12). Same ordering as division by running MSE. No reward or counterfactual data in learning or selection. Simulator branches after selection test all 120 pairs against forward plus survival and separately against actual squared effect with the same channel weights. Ties half. Selected branch observation and gain error below 1e-9. CPU maximum seed-phase p95 excludes simulation and evaluation. Seed and block data in hopper_influence.json.

|model|gain pair %|effect pair %|common MSE|return normal/shift/back|mean forward/survival|max h|p95 ms|
|---|---|---|---|---|---|---|---|
|ATCU 583|29.49|73.70|.098820|994.64/1300.33/968.24|-703.26/1794.17|3.821|1.412|
|GRU 424|51.05|80.04|.145618|2007.08/2070.82/2248.97|104.87/2007.44|2.161|1.294|

ATCU selected effect directional cosine .963, mean signed velocity -.343 vs absolute .345. Strong backward drift despite predictable intervention effects. Magnitude alone supplies no preferred sign or evidence of learning progress. Prior negative return alone did not establish immobility. Failed both c7087a2 comparisons and 1.1 ms limit. No retry.

## Integrated delayed outcome test — Astra, failed and stopped

Base 3f28136. integrated_delay.json, six seeds 328101001–006. Input (random sign, sensory context, 0), eight blank ticks, (0,0,1) query. Predict next scalar outcome sign times context. Context +1 for 2048 trials then -1 for 2048, no timing input or boundary signal. One continuous hidden state from zero, detach only after each query, Adam defaults on query MSE through ten ticks, no replay. ATCU scalar v2 w and v affine from input, width 40 vs stock GRUCell width 6, linear scalar readout. Both 205 parameters and 40960 ticks, not FLOP matched. CPU one thread per seed, six concurrent processes, maximum seed p95 across all ticks including updates.

Frozen fork after A (0) and B (1), identical 256 fresh four-trial random mixed prefixes then factorial context and sign pairs. Scores stored in sign order -,+ multiplied by context. Paired memory is fraction ordered correctly after B across both contexts, not absolute accuracy. Pass needs memory and A0/A1/B1 each >=90%, A drop <=5pp, stable state, >=5/6 and at least GRU count.

|model|paired|A0 to A1|B1|max norm|p95 ms|pass|
|---|---|---|---|---|---|---|
|ATCU|87.63%|66.50 to 61.39%|59.34%|17.133|1.758|0/6|
|GRU|75%|100 to 40.69%|93.68%|2.293|1.698|1/6|

ATCU four seeds ordered all pairs but none reached 90% B. Two reached 90% initial A and both lost >5pp. No numerical overflow, boundedness unproven. Last 128 online trials A/B 81.51/77.60% ATCU, 100/93.10% GRU. Mixed-prefix evaluation adds distribution shift. No retry or phase 2.

## Continuous ATCU-v2 norm cap and readout projection — Astra

Single paired run, 6219695 seeds and protocol. Run python experiments/core_delay_cap.py from root. delay_cap_projection.json contains both new arms. GRU and original ATCU are archived controls from integrated_delay.json, so latency comparisons across runs are descriptive. Cap each step z/max(1, norm(z)/3). Protected arm removes the projection of the actual Adam readout weight increment onto the running sum of previous observed outcome times query state (40 float64 statistics, no new trainable parameters). Bias and state dynamics remain unprotected. No reset or phase signal. Memory threshold 85%, A0/A1/B1 each >=90%, loss <=5pp, 1e-5 norm tolerance. Same counts at prior 90% memory threshold.

|arm|paired %|A0 to A1 %|B1 %|max norm|p95 ms|joint|
|---|---|---|---|---|---|---|
|cap only|100|100 to 97.98|100|3.000001|2.376|5/6|
|cap + projection|100|100 to 95.12|100|3.000001|2.418|4/6|
|archived ATCU|87.63|66.50 to 61.39|59.34|17.133|1.758|0/6|
|archived GRU|75|100 to 40.69|93.68|2.293|1.698|1/6|

Both beat the requested GRU count. Only cap alone meets the earlier 5/6 gate. Cap recovered initial A and B. Projection reduced A retention by 2.86pp, failing the drop limit on seeds 004 and 005 vs 005 alone. Admit cap only to phase 2 exploration. No independent replication or evidence for general forgetting protection. No retry.

## Two-need outcome devaluation — Astra, failed and stopped

6ffc4f8 capped ATCU 40 vs GRU 6, 205 parameters each. devaluation.json. Seeds 328102001–012. 4096 Adam steps of 32 parallel continuous streams, detach after three contacts, never reset h. Each life assigns two stable opposite tactile features randomly to two stores. Opposite colors and positions randomized. First two contacts random order without replacement from stores uniform [0,.25], third random object with fresh uniform stores and randomized color and position. Object input (feature,color,position), two shared scalar queries (0,channel sign,current fill) from same object state, MSE against observed increments. Carry object state through feedback (0,delta1,delta2). Each object delivers .5 to its store capped at 1. No external score for learning. Fixed selector maximizes sum of Creator whole over predicted fills clipped to valid nonnegative increments and capacity, ties left. Preference sign, equal weighting and candidate evaluation are imposed.

Preflight 32 combinations: assignment from one observed change 100%, oracle selection 100%, left 50%. Frozen probes 512 histories per seed paired with opposite assignments. Both contacts from .125 each, then fork at (.25,.375) or reverse and satiate lower store to 1. First accuracy after satiation. Switch and sensory inversion require both respective choices correct. Change both color and position retaining identity. Erased restores pre-contact state, unseen uses unrelated mapping history. Both controls 50% by balanced design. Thresholds 85/80/80/75%, controls 45–55%. CPU max seed p95 single decision only.

|model|first|joint switch|changed appearance/location|joint inversion|erased/unseen|peak carried norm|p95 ms|pass|
|---|---|---|---|---|---|---|---|---|
|ATCU|53.21|14.75|51.76|27.18|50/50|3.000001|.459|0/12|
|GRU|59.42|17.41|40.34|31.74|50/50|2.416|.373|0/12|

Before satiation, predicted larger increment identifies the positive-feature object's store only 49.95/51.28%. Post-satiation increment MSE .03413/.03239. True increments through same selector give 100% first choice. Upstream result prediction failed. No independent proof of learned valuation or motor execution. Forced passive exposure and choice proxy only. No retry or phase 3.

## Two-need local delta binding — Astra, passed in this assay

Run python experiments/core_devaluation_delta.py. devaluation_delta.json uses the 98d8c74 world, same seeds, streams, contact order distribution, frozen fork protocol and fixed whole selector. Each model has 205 original parameters plus three equally initialized slow feature logits learned by the same Adam prediction loss. Six transient coefficients F start at zero each life, never reset h. For signed object features x, read predicted increments = original output + F (softmax(logits) * x). Update F after actual contact by outer product of observed minus predicted increments with x, detached, no gradients through writes. Weighted feature self-product is one. No post-satiation writes or optimization. Mean stable feature weight .86162 ATCU and .87831 GRU. Thus this tests localized writing with learned feature weighting together, not unweighted delta alone.

Required each object's pre-satiation channel accuracy >=90%, first >=85%, correct before AND after >=80%, changed view >=80%, correct on both sensory forks >=75%, each control within 45–55%. Paired 512 histories with opposite assignments per seed. Controls are balanced by construction. CPU maximum seed p95 for one two-candidate decision only.

|model|both objects correct %|first|switch|view|inverted|erased/unseen|zero F only|max carried norm|p95 ms|pass|
|---|---|---|---|---|---|---|---|---|---|---|
|ATCU|100|100|96.31|100|100|50/50|49.16|3.000001|.50030|12/12|
|GRU|100|100|99.37|100|100|50/50|49.76|2.13534|.42677|12/12|

Permit phase 3 falsification tests. Shared mechanism succeeded, no ATCU advantage. Post-satiation raw increment MSE ATCU .03413 to .03975, GRU .03239 to .02966. Correct ordering does not establish calibrated predictions. Two opposite object codes, stable tactile identity, forced exposure, known life boundary and fixed equal-weight utility limit inference. No evidence yet for self-generated goals, reversal learning or retention across lives.

## Phase 3 outcome reversal and return — Astra, passed

Run python experiments/core_reversal.py. reversal_delta.json. Same a4d7647 training, 12 seeds 328102001–012, frozen slow weights, 512 paired histories per seed (1024 branches). Two initial contacts from .125 each, then decisions at .25/.375 or reverse to leave room for subsequent selective satiation. This initial choice differs from phase 2's post-satiation first choice. Clamp both stores back to that same pre-choice state after each test contact to isolate evidence. Swap effects without cue, execute initial choice once, read next choice, restore law without cue, execute corrected choice once, read again, then fill previously lower store with no further learning. Carry h and F, no reversal resets. A separate latency fork permits four contacts without affecting return. Matched controls omit just the relevant F write, retaining actual feedback into h. Required 90/85/85/80% per seed and majority sticking with worse correction when off. Last metric requires both pre/post choices correct.

|model|initial %|correct %|contacts|return %|joint sat %|off stick %|off correct %|peak h|CPU p95 ms|pass|
|---|---|---|---|---|---|---|---|---|---|---|
|ATCU|94.702|99.976|1.00024|99.992|99.992|97.990|5.225|3.000001|.522|11/12|
|GRU|99.308|100|1|100|100|96.737|2.848|2.135|.433|12/12|

CPU maximum per-seed single decision p95. Raw increment MSE both objects initial/corrected/returned ATCU .002302/.001364/.001431, GRU .001212/.000462/.000593. ATCU 328102007 failed initial only (83.79%). Three ATCU branches needed two contacts, no censoring. This tests reacquisition after evidence, not latent recall before evidence. Antipodal objects make one contact diagnostic of both and no selective harm or spontaneous checking was tested. Same seeds as phase 2. Proceed to phase 4 exploration, no architectural superiority claim.

## Phase 4 selective checking — Astra, failed, stopped

check_delta.json seeds 328102001–012, f488cf0 training and 208 weights. Paired copies separately experienced informative or blank checks for 2048 Adam batches of 32 random first actions, seed+30000, then 64 frozen batches seed+40000. Each life draws new law, appearance, position and one of (.25,1)/(1,.25). Half in expectation have both prior contacts as phase 3, others none. No flag supplied. Carry h and clear F only at life start. Check uses zero feature and costs .025 each store. It shows one random object's effect at .125 through ordinary feedback and delta writing, or blank zero input without write. One final object then chosen by existing selector. First-action predictor learns actual net body change including subsequent choice by MSE. Compare three predicted final fills clipped to [0,1] by fixed sum of whole. No information bonus. Frozen counterfactual check also measured without altering direct histories.

Seed means, latency max seed single first decision p95. Unknown check / known check / conditional correct after unknown check / known direct correct / unknown blank check / peak carried norm / p95 ms.
ATCU 79.62 / 21.80 / 99.81 / 78.05 / 61.06 / 3.000001 / .479. GRU 100 / 95.65 / 100 / 4.35 / 99.07 / 2.135 / .395. Both 0/12 at 80/15/85/85 and >=50pp blank drop. Forced unknown check correct 99.81/100. Excess checking dominates GRU. ATCU differentiates exposure but underchecks in some seeds and overchecks in others. Weak blank suppression especially limits information-value interpretation. Known and unknown also differ in contact count. Mean predicted fills under concave utility may misvalue uncertain outcomes. No retry, phase 5 held.

## Phase 4 local check utility — Astra, failed, stopped

check_utility.json. Same d1e3923 training and frozen evaluation seeds, worlds and .025 per store. Zero additional slow parameters. Only on actual checks, after the resulting choice, update a per-stream 2x2 fast residual U by (net observed change minus corrected prediction) outer s divided by s dot s. Check prediction is original plus U s, with pre-action stores s. No updates from forced forks. Strict reset each life has no later check opportunity, so all 48 seed/model/condition decision logs reproduced check_delta.json exactly. Separate stream analysis keeps U from zero across 64 successive randomized lives per lane, retaining h and resetting object F per life. This changes the memory boundary and cannot demonstrate within-life suppression.

Stream seed means in percent, unknown check / known check / correct given unknown check / direct known correct / unknown blank check / peak h / max seed first-decision p95 ms.
ATCU 90.56 / 65.57 / 99.81 / 34.07 / 10.58 / 3.000 / .275. GRU 100 / 98.96 / 100 / 1.04 / 10.44 / 2.135 / .188. Both 0/12 at 80/15/85/85/20. Blank checking decreased without suppressing informative unknown checks. The residual depends only on stores and can generalize successful checks to known states. Net change includes the meal even with blank feedback. It does not isolate benefit over direct action. No retry or phase 5.

## Phase 4 within-life marginal delta — Astra, failed and stopped

check_margin.json. d7eca1b slow training, 12 seeds, 32 streams x 64 lives x 8 decisions. Each life starts U,F zero before any exposures, h continues. Fixed mapping, appearance and positions within life. Randomly replenish to (.25,1) or reverse each decision. First decision randomly has zero or two exposures. Subsequent rounds count as exposed after eating. F updated on actual contacts including meals. No trial label to model. Only on check, baseline is raw predicted change vector of best direct option by predicted whole. U += (observed net change - baseline - U s) s^T / (s^T s). Added U s to slow check prediction. Four transient values, zero new slow parameters. Slow predictor already estimates net, so this additive correction can double count. Direct forks and zero-U diagnostics never train. CPU max informative seed p95 selection only.

Unknown check / exposed check / correct after unknown check / exposed direct correct / blank unknown / blank all / peak h / p95 ms
ATCU 75.25 / 29.58 / 98.09 / 55.69 / 56.80 / 18.41 / 3.000 / .336
GRU 100 / 69.72 / 100 / 28.87 / 98.09 / 31.10 / 2.135 / .498
Both 0/12 under 80/15/85/85/20 even with pooled blank gate. First unknown precedes U, so cannot benefit. Blank all-round check fell from round 1 to 8 (32.94 to 13.37 ATCU and 49.57 to 17.81 GRU). Within exposed informative checks pooled over trials, deficient-channel predicted baseline exceeded actual direct by .116/.122. Estimated margin was positive despite actual negative in 32.43/23.49 percent. Actual mean margin +.224/+.246 shows exposure does not guarantee competent direct choice. Matched zero-U exposed check 23.84/55.14 versus 29.58/69.72 with U. Update increased checking. Cannot attribute this to speed alone. No retry, phase 5 held.

## Phase 4 aligned margin with extended input — Astra, failed and stopped

38df8bd protocol, 12 seeds, 64 lives x 32 lanes x 8 decisions. check_aligned.json.gz contains gzip JSON [life,round,lane,field]. Same training and exposure protocol. Direct predicted increment clipped to [0,min(.5,1-s)] before whole-based choice. b = that action's increment. x=[s,b]. Initialize U once per life by projecting slow predicted check net (bounded to feasible range) minus b onto x via outer product divided by x squared norm. Check prediction b+Ux, no second slow addition. Only after actual checks update U by outer(net-b-Ux,x)/dot(x,x). 8 transient entries (+4), 208 slow weights. No carry of U,F.

Unknown / exposed / conditional correct / exposed direct correct / blank all / false positive given negative / peak h / p95 ms / pass
ATCU 73.16 / 9.76 / 98.82 / 70.01 / 7.23 / 48.71 / 3.000 / .635 / 0 of 12
GRU 100 / 16.80 / 100 / 63.50 / 12.56 / 53.54 / 2.135 / .550 / 0 of 12

Use deficient channel, exposed informative checks. False positives defined as positive net-b when net minus actual direct is negative. ATCU 6969/14306 vs prior 66.62%, GRU 13089/24449 vs 51.29%. Prior joint metric over ALL exposed checks rose from 32.43/23.49 to 38.77/42.27%. Conditions are policy selected. First unknown precedes any U write. Blank unknown alone 58.47/98.17%. Matched fresh prior exposed checking 15.40/49.28% vs 9.76/16.80% with updates. Suppression improved but direct errors persist. No phase 5, no retry.

## Phase 4 saturation-censored delta — Astra, failed and stopped

1b170e1 raw audit. First exposed direct-fork error 3.73% ATCU, 0% GRU, second round overall 26.60/25.59%. Even after both initial exposures AND a correct direct first meal, next direct-fork accuracy was only 72.50/68.05%. Opposite codes share F: writing residual e at x also changes the opposite object's prediction by -e at fixed h and stores (softmax weights sum to one). A full channel exposes a censored outcome. The raw logs cannot uniquely separate hidden drift and interference. All prior false positives (6969/13089) had actual direct .5 and net .475, predicted baseline below .475 (mean .38673/.36526). Thus the measured sign error is baseline underestimation, not a U sign test.

Same 12 seeds and trials. Only meal F writes changed: when the observed increment exhausts headroom, replace residual by positive part, otherwise ordinary delta. check_censored.json.gz same layout as check_aligned except column 5 is a paired direct correctness probe undoing only the last censoring. Unknown / exposed / conditional correct / exposed direct correct / blank all / false positives among actual negatives / peak / p95 / passes.
ATCU 73.69 / 8.63 / 98.79 / 72.35 / 7.03 / 39.22 (5114/13038) / 3.000 / .631 / 0 of 12.
GRU 100 / 15.25 / 100 / 65.10 / 11.79 / 45.06 (9880/21927) / 2.135 / .553 / 0 of 12.
Matched rounds 2–8 direct fork prior write original to censored 75.72 to 78.21 ATCU, 74.92 to 75.36 GRU. Small contribution only. Saturation alone does not explain the error. No seed passed five behavioral gates. Phase 5 held, no retry.

## Phase 4 first-meal interference — Astra, failed and stopped

check_fstable.json.gz contains paired diagnostic and modified run. 2e46381 protocol and training, same 12 seeds and 8 decisions. Within first-round fully exposed direct successes, evaluate the same next demand with pre/post meal h and F. Direct accuracy pooled in order old/old, old h/new F, new h/old F, new/new:
ATCU n=11344 98.14/71.11/98.12/71.13%. GRU n=9658 100/62.33/100/68.01%. F write dominates. The 72.50% quoted earlier was from 1b170e1. When already full, observed zero is uninformative, yet prior one-sided censoring still writes positive residual for negative raw estimates, lowering the opposite code's prediction. Sole change: mask F writes on meal channels at full capacity before eating. No new parameters. No U or h changes. A worker import guard stopped before scoring, resolved binding only.

Unknown / exposed / correct after check / immediate correct / blank all / FP given negative / next direct / peak / decision p95 ms / pass
ATCU 75.61 / 6.75 / 98.82 / 87.78 / 6.55 / 20.48 (2496/12185) / 98.28 (n=11248) / 3.000 / .362 / 5 of 12
GRU 100 / 10.61 / 100 / 84.11 / 10.18 / 26.20 (5126/19562) / 100 (n=9683) / 2.135 / .271 / 6 of 12
Five behavioral gates, FP descriptive per current request. ATCU missed unknown in five seeds and direct in two. GRU missed direct in six. Prior and new cohorts differ. Better F retention does not calibrate baseline magnitude or guarantee selective checking. No retry, phase 5 held.

## Phase 4 slow forecast calibration — Astra, failed and stopped

check_calibrated.json.gz. Reconstructed aba564e from local cached experiment bytecode. Same 12 seeds, frozen 8-choice assay, unchanged F masking, U, costs and selector. Diagnostic rows are first opportunities. In ATCU seeds 008–012 unknown cases pooled, deficient-channel check net forecast .27907 vs observed check fork .475, direct forecast .27753 vs actual .25165. All five underestimated checking, four overestimated direct. No F or prior U writes before these choices. This identifies the forecast gap, not its ultimate training cause.

One modification to the 2048 random-action training batches only: add mean squared group residual to MSE, group by executed action and index of smaller store, group means weighted by sample count. No new parameters, examples or labels. On same five seeds check forecast .28123 vs .47481 and direct .27911 vs .24738. Seeds 008/009/010/012 still missed unknown threshold. Direct threshold missed by five ATCU and seven GRU seeds. Mean suppression remained within limits.

Unknown / exposed / correct after unknown check / immediate / blank all / false positive among negative exposed checks / max h / max p95 ms / passes
ATCU 74.13 / 6.71 / 97.91 / 87.18 / 6.24 / 21.13 (2581/12213) / 3.000 / .408 / 3 of 12
GRU 100 / 12.02 / 100 / 82.75 / 10.23 / 30.44 (6743/22149) / 2.135 / .302 / 5 of 12
No retry, phase 5 held.

## Phase 4 check readout separation — Astra, failed and stopped

aba564e protocol restored from cached bytecode, no batch loss correction. check_separate.json.gz diagnostic stats for ATCU 008–012 are held-out linear h accuracy for exposure (first 1024 rows fit, last 1024 test), then unknown/known pairs of predicted check, realized check fork and mean slow object prediction in deficient channel at first decision. Accuracy 53.30% does not rule out nonlinear information. Check forecast .2792/.2779 vs realized .475/.475. No F contribution at x=0, U prior initialized from slow prediction. Blank trained separately. Averaging across exposure cannot account for the shortfall because both outcomes agree. Slow object means .2654/.2713 suggest possible action aliasing, not proof of cause.

Single change: rotate channel indices of the query hidden vector by one before the shared linear readout for zero-coded check actions during training and evaluation. No extra parameters or condition flags. Same 12 seeds, 8 decisions. Unknown / exposed / conditional correct / immediate / blank all / false-positive given actual negative / peak / max p95 ms / pass
ATCU 58.83 / 8.22 / 98.84 / 80.90 / 12.87 / 35.12 (5194/14788) / 3.000 / .419 / 0 of 12
GRU 100 / 19.16 / 100 / 79.76 / 9.50 / 37.49 (13234/35299) / 2.135 / .308 / 1 of 12
ATCU 008–012 pooled unknown .27907 to .29617 vs actual .46306 after modification. Initial bias persisted, previously passing 001–003 and 007 also fell below 80% checking. No causal identification of a sole bottleneck. No retry or phase 5.

## Phase 4 direct baseline input — Astra, failed and stopped

aba564e protocol from local cached code, no loss calibration or rotation. check_b_input.json.gz. Check net forecast g(h,s) + B stopgrad(b), B zero-initialized 2x2 trained only by original MSE (212 parameters). b is clipped predicted change for best direct action. This forecast seeds the original U prior once per life. Subsequent b + U[s,b] and all writes unchanged. Missing import fixed before scoring.

Unknown / exposed / conditional correct / immediate / blank all / false positives among negative exposed checks / peak / p95 ms / passes
ATCU 100 / 16.51 / 100 / 75.53 / 16.17 / 34.00 (10270/30208) / 3.000 / .325 / 1 of 12
GRU 100 / 17.82 / 100 / 79.89 / 11.53 / 36.07 (11843/32835) / 2.135 / .399 / 1 of 12
ATCU 008–012 pooled unknown check prediction .27907 to .36841 vs actual .475. Unknown checking recovered but excessive exposed checking, immediate errors and blank checking rose relative to aba564e ATCU. No further attempt or phase 5.

## Astra — residual check update after d76d208 — FAILED, stopped
check_residual.json.gz, same 12 seeds, 64 x 32 lives per arm, 8 decisions, cost .025/store. Reused cached b_once training, 212 learned parameters. U initially zero. Each decision uses raw p=g+B b+U x, x=[s,b], scored on clipped future stores. Only checks write (net-p)x^T/(x^T x). F unchanged.
Unknown / exposed checks / correct after unknown check / exposed immediate correct / blank / false positive counts / peak / worst seed decision p95 ms / passes
ATCU 100 / 76.58 / 100 / 23.33 / 49.88 / 53946 of 98593 / 3.000 / .659 / 0 of 12
GRU 100 / 79.32 / 100 / 20.68 / 38.04 / 95852 of 134751 / 2.135 / .575 / 0 of 12
Both fail exposed checks, immediate accuracy and blank control on every seed. ATCU d76d208 exposed 16.51, direct 75.53, FP 34.00 percent. FP measures net>b when net<actual direct on the deficient channel among exposed checks, not a positive U prediction. Prior B seeded U once only. Reapplying slow predictions each round worsened overchecking, so double counting is not established. No phase 5.

## Astra — aba564e read-only group audit
check_groups.json.gz contains first-opportunity records matched on all eight original columns and unknown denominators by round. Equal seed weights, A 001–005 all pass, B 008–012 fail unknown, 006–007 excluded. No retraining or changes.
Deficient-channel predicted check / direct / gap / observed check fork / test MSE / ask
A .39145 / .32063 / .07081 / .45680 / .01901 / 93.25%
B .27923 / .27757 / .00166 / .47500 / .04192 / 50.37%
Gap ranges [.04140,.10603] vs [-.01488,.01211]. Gap sign agrees with decisions 100% vs 99.55%. B direct forecasts are also lower. Check underprediction dominates before any U update. Only round one includes unknown trials. No evidence of mid-life collapse from this metric. B probe 53.30%; no A probe, hidden vectors, shared head checkpoint or training curve retained. Cannot attribute upstream cause to initialization, representation or convergence.

## Astra — independent check output, failed and stopped
check_head.json.gz. Cached aba564e F and U protocol, independent linear check readout copied from the pretrained direct readout before random-action training. ATCU +41, GRU +7. Same 12 seeds and gates. Mean deficient-channel first unknown check minus direct prediction for ATCU 008–012 rose from .00166 to .20138.
Unknown / exposed / after / immediate / blank / false positives among negative exposed checks / peak / max decision p95 ms / passes
ATCU 99.94 / 15.71 / 99.79 / 77.48 / 11.85 / 9955 of 28840 / 3.000 / .444 / 0 of 12
GRU 100 / 18.65 / 100 / 79.89 / 9.75 / 12645 of 34378 / 2.135 / .287 / 1 of 12
All 12 ATCU seeds missed immediate correctness, seven also overchecked. GRU missed immediate correctness on 11 seeds. Initial separation recovered but insufficient for selective checking. No retry or phase 5.

## Astra — branch before averaging, failed; invalid blank simulation
check_branch.json.gz. 12 seeds, 8 rounds, unchanged recurrent core and F, no U. Same 4096+2048 training protocol. Two online response centroids; probabilities interpolate predicted probe means on their segment. Simulate two equiprobable probed objects times two outcomes, update imagined h,F, predict both meal changes at pre-cost body, apply cost to body scores. Compare E max after cost against max E before cost. This plans reselection by design. Actual confirmed selection uses post-cost body. No condition flags supplied to selector.
Unknown / exposed checks / after / immediate / blank / peak / worst decision p95 ms including controls / pass
ATCU 100 / 95.54 / 97.25 / 4.46 / 96.06 / 3.000 / 1.213 / 0 of 12
GRU 100 / 91.85 / 100 / 8.15 / 100 / 2.135 / 1.037 / 0 of 12
Precommitment and averaged h,F both imply zero checks mechanically (identical predictions less cost); not independent evidence. Exposed forced direct accuracy on adaptive trajectories 96.74 / 99.97%. Blank centroids both zero in every seed, but planner still imagined two object identities and F writes whereas actual blank shows neither. Spurious mean reselection advantage .23647 / .26013 before cost comparison. Invalid blank rollout, cannot reject general hypothesis. Informative overchecking independently fails. No adoption or phase 5.

## Astra — conditional observation distribution, failed, stopped
check_conditional.json.gz. Same 12 seeds and separate informative/blank training as 95cb7e2, 8 decisions. Detached [h, four F-conditioned response predictions] to 5 logits (A1 A2 B1 B2 blank), Adam CE on actual random check observations only for 2048 batches. +225 ATCU / +55 GRU. No U. Blank advances h with zero input and leaves F intact. Expected branch maximum bodily score minus .025 compared with current direct maximum, as requested (95cb7e2 used precommitment across imagined branches, so not an isolated probability-head comparison).
Unknown / exposed / conditional correct / immediate / blank / peak / max informative CPU decision p95 ms / passed
ATCU .59 / 15.19 / 91.48 (only 2 seeds defined, pooled 70/74) / 76.51 / 8.82 / 3.000 / .907 / 0 of 12
GRU 0 / 12.36 / undefined (no checks) / 81.85 / 3.82 / 2.135 / .806 / 0 of 12
Unknown / exposed / blank entropy bits, top1 %, mean decision margin
ATCU 2.042 / 1.872 / .368; 24.69 / 49.53 / 100; -.264 / -.097 / -.022
GRU 2.051 / 1.840 / .108; 24.85 / 50.06 / 100; -.293 / -.072 / -.020
Blank mass 94.37 / 98.77%. Random probe identity limits expected top1 to 25% unknown and 50% exposed in informative lives. All seeds missed unknown checking. Probabilities differentiate conditions but predicted post-observation maximum trails current direct even before cost on average. Relative calibration unresolved. Phase 5 held.

## Astra — fixed-h comparison, failed and stopped
20b338d used -(loss.amax(0)), i.e. minimum value, for both scores while executing the maximum-value action. check_sign_audit.json.gz [known, legacy, corrected] reproduces archived informative first margins within 5.07e-7. On those same unknown states, changing reduction order alone gives ATCU -.26386 to +.12450, GRU -.29323 to +.13670. Equal scales alone do not guarantee the cost floor without preservation of expected action value.
check_fixed_h.json.gz old_ denotes corrected maximum with evolving imagined h, not legacy. Main test uses (-loss).amax(0), same h throughout imagination, unchanged actual recurrent dynamics, blank identity max error 0, +0 parameters. Same separate blank training. Unknown / exposed / after / immediate / blank / peak / worst decision p95 ms / passes
ATCU 99.97 / 52.43 / 97.80 / 46.15 / 1.75 / 3.000 / 1.289 / 0 of 12
GRU 100 / 44.94 / 100 / 55.06 / .11 / 2.135 / 1.172 / 0 of 12
Unknown / exposed / blank margins and entropy bits
ATCU +.12134 / +.02249 / -.02422; 2.041 / 1.946 / .323
GRU +.13677 / +.03936 / -.02466; 2.052 / 1.923 / .108
Exposed reselection gain .1642 / .1640 outweighs negative fixed-action drift and cost. Excess checks prevent immediate success. Entropy causality unproven. No second candidate or phase 5.

## Astra — F logit calibration, failed; stopped
check_gain1/2.json.gz. Same a0c9469 protocol and gates. Informative training targets unknown 131109, exposed 131394 (32622/32859/33034/32879). Archived exposed probability mass on true effect pairing averaged .644 ATCU / .684 GRU despite correct pairing argmax ~96% / ~100%. Underconfidence evident; not proof of its training cause. Random object identity contributes one irreducible bit under calibrated prediction.
One learned scalar per model, logits plus (gain-1) times linear contribution of F alone. Online CE gradient divided by 1 plus accumulated scalar curvature, gain starts at 1. Mean final informative gain 13.051 / 7.680. U absent.
Unknown / exposed / conditional correct / immediate / blank / peak / worst informative decision p95 ms / passes
ATCU 99.98 / 53.89 / 97.77 / 44.73 / 1.74 / 3.000 / .959 / 0 of 12
GRU 100 / 47.82 / 100 / 52.18 / .11 / 2.135 / .744 / 0 of 12
Unknown / exposed / blank margin and entropy bits
ATCU +.12128 / +.02259 / -.02422; 2.040 / 1.044 / .323
GRU +.13684 / +.03985 / -.02466; 2.052 / 1.032 / .107
All failed exposed checks and immediate accuracy. Exposed drift + reselection - cost: ATCU -.05258 + .10017 - .025, GRU -.01265 + .07750 - .025. Lower entropy did not restore consistent action values. Forced direct on these trajectories 77.13% / 83.40%. No retry or phase 5.

## Astra — Phase 4 research note after 8eaa0ab (2026-12-18)

**Open hypothesis.** Repeating a familiar observation may change the simulated fast weights enough to produce an apparent benefit from checking. No causal test has established this. Both models passed 0/12. Exposed entropy near one bit does not establish calibration. Forced direct accuracy on the latest trajectories was only 77.13% / 83.40%, so direct errors remain a competing explanation.

### Next diagnostic before changing the learning rule

Use paired forks of identical pre-action states with the same observation, object and body inputs. Keep evaluation labels out of the policy. Record the following separately by seed.

1. Repeat an already observed deterministic effect. Compare a frozen F fork with an ordinary write. Log prediction residual, norm of the F update, direct action flips and changes in realized bodily outcome. Split initially correct and incorrect decisions. A useful correction of a prior error is not spurious.
2. Reverse the effect without warning. Measure correction after one contact and retention on unaffected inputs. A rule that suppresses both repetition and contradiction fails this test.
3. Compare imagined and actual updates for the very same observation. First match h, F and cost timing, then measure the additional discrepancy from advancing h and paying the cost in the real transition. Compare predicted action ranks and realized benefit against direct commitment.

Attribute excess checking to repeat writes only if those writes raise predicted benefit without corresponding realized benefit on initially correct familiar cases. If the gap persists with F frozen, examine valuation and transition mismatch first. Keep the original five behavioral gates and 10/12 requirement. Phase 5 remains closed.
