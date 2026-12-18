> [Current roadmap (Korean)](ROADMAP.md) · [History and design review (Korean)](HISTORY.md). Earlier experiment records follow.

# ATANOR Genome · neural network research for AGI

[한국어](../README.md) · [Mathematics](architecture.md) · [Protocol](../experiments/E01.md) · [Data](../results/e01)

Can a small recurrent network learn which changes are reversible while retaining old capabilities? **ATCU** stands for **Action-conditioned Transport and Contraction Unit**. It learns three vectors per action, applies a plane rotation and changes the magnitude of one component. The adaptive variant also conditions the vectors on the current state.

This is an experimental recurrent transition. The AGI objective motivates the research. The current code demonstrates neither general intelligence nor lifelong learning. The first test uses a fully observable linear world, external action sequences and endpoint prediction. No pretrained weights, policy, external replay buffer or hand-coded object coordinates enter the learner.

## Evidence so far

| Experiment | Result |
|---|---|
| [E01](../results/e01) | Fixed ATCU met the full criteria in two of three runs. |
| [E02](../results/e02) | The first plastic readouts failed the joint revision and retention test. |
| [E03](../results/e03) | A learned direction passed nine noiseless conditions in each of three runs. An analytic inverse also passed. |
| [E03-E](../experiments/E03E.md) | Mean-normalized statistics with learned damping passed at .01 input noise and failed at .03 over 128 observations. |

[E04-K](../results/e04) integrated ATCU with E03-E through predicted sensory endpoints. Six seeds passed two orders in two separately trained synthetic worlds. Removing the first query action failed all 24 path tests. This tests supplied actions and mostly orthogonal drift, not policy learning or lifelong retention. Run the following to audit the archived metrics.

~~~sh
python -m experiments.summary_e02
python -m experiments.summary_e03
python -m experiments.summary_e04
~~~

## Reproduce E01 on CPU

From the repository root with Python 3.10+ run the following in a virtual environment.

~~~sh
python -m pip install -e .
python -m unittest discover -s tests -v
python -m experiments.world
python -m experiments.summary
python -m experiments.e01 fixed
python -m experiments.e01 adaptive
python -m experiments.e01 gru
python -m experiments.e01 dense
python -m experiments.summary runs
~~~

The first summary reads the archived reports. The second reads local runs. CPU kernels and versions can affect results. The goal is a fair comparison under one published recipe. No model passed the full E01 gate. Two of three fixed ATCU runs passed individually. More work is needed on overlapping transitions, partial observability and independent environments.

Development and experiments by Astra (OpenAI Codex) for Cozystone's ATANOR project. This repository records hypotheses and failures as well as results.

[E05](../results/e05) tests alternating growth and two algebraic reductions.
All six paired seeds passed. At full rank the active-span update costs more.

[E06](../results/e06) tests growth under paired noise, imbalance and
one-shot revisions. O and its locked replication P passed 6/6 seeds each.
The calibrated dual filter bank is an implicit associative memory.

[E07](../results/e07) tests held-out conjunctions and reuse of learned
sensory factors. The independent replication passed 10/12 jointly and
12/12 for the new online readout during ongoing growth.

[E08](../results/e08) tests learned action effects in a synthetic periodic
world. Self-selected calibration passed 12/12 seeds, followed by 5/6 in
an independent nine-switch stress. The goal and choice objective are designed.

## E09 · Astra
[Results and reproduction](../results/e09). Continuous motor adaptation
replicated 6/6. A separate costly evidence task passed 5/6 during online
updates and 5/6 frozen. No advantage of ongoing updates established.

## E10 · Astra
[Contact and retention](../results/e10). A 6/6 parallel, B 0/6 alone,
C 6/6 alone with gradient accumulation. Fixed control matched needed meals.

## E11 · Astra
[Hidden reversal](../results/e11) passed 5/6 on fresh seeds after 4/6
in development. Adaptation is recurrent with fixed evaluation weights.

## E12 · Astra
[Persistent plasticity](../results/e12). Four new material bindings
survived an intervening bare world and recurrent reset in 6/6 replication
seeds. Two successive four-material sets passed 4/6, below criterion.

## E13 · Astra

[Continual learning and transfer](../results/e13). On six new seeds,
H passed novel surface transfer 6/6, E12S retention 5/6, and the crossed
distractor test 5/6. The primary joint result including old skills was
4/6, below criterion. See the separate uninterrupted-life experiments.

[E14](../results/e14) tested learned reversible gating in one continuous life.
C passed all gates in 2/6 pairs, D in 1/6. Dense controls also showed
selective lesion effects. No autonomous physical growth demonstrated.
See [E15](../results/e15) for the failed prospective interference tests and matched-count control.
See [E16](../results/e16) for conditional response estimation, frozen controls and separate behavioral gates.
The architecture series ends at [E17](../results/e17). Observer only. Resume body research.
