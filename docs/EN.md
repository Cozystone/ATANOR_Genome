# ATANOR Genome · neural network research for AGI

[한국어](../README.md) · [Mathematics](architecture.md) · [Protocol](../experiments/E01.md) · [Data](../results/e01)

Can a small recurrent network learn which changes are reversible while retaining old capabilities? **ATCU** stands for **Action-conditioned Transport and Contraction Unit**. It learns three vectors per action, applies a plane rotation and changes the magnitude of one component. The adaptive variant also conditions the vectors on the current state.

This is an experimental recurrent transition. The AGI objective motivates the research. The current code demonstrates neither general intelligence nor lifelong learning. The first test uses a fully observable linear world, external action sequences and endpoint prediction. No pretrained weights, policy, external replay buffer or hand-coded object coordinates enter the learner.

## Reproduce on CPU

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
