# Private active sensing | Astra

[Registration](../../docs/SPRING.md) at 79a422d. Primary data at 8001832.
Pass in this synthetic experiment only. The second run adds exploratory
interventions, reproducing the original fields exactly on this machine.

## Question

Does selecting a movement using this particular learner's current
prediction improve what it learns? Unlike E15/16 (predict effects of a
weight update), the intervention is upstream of which data arrive.

Three independent hidden signs determine a scalar noisy response to
a unit motor vector. After the same three axis measurements, the model
chooses two continuous movements. A shared MLP maps each signed forecast
to a motor component before vector normalization. An update network sees
the executed component, sensory result and signed innovation. Gradients
through simulated measurements teach movements by squared error on
fresh noisy future measurements at all three stages. No target movements,
reward, confidence labels or trial lookup. The experimenter specifies the
initial sweep, homogeneous channels, feedback wiring, movement budget,
physics gradients and prediction objective. This makes uncertainty useful
by design. In this symmetric binary problem the magnitude of a calibrated
conditional mean determines its variance. That shortcut need not transfer.

## Results

Each row uses 4096 paired bodies with two independent noisy histories each.
Common test draws across fits and noise levels. Gains are 1 - own MSE /
control MSE. Same exchanges the motor input with the paired history while
keeping the observer intact. Stale freezes the motor forecast after the
initial sweep. Accuracy reads predicted signs, not physical task execution.

Seed | Noise | Initial / first / final latent MSE | Accuracy | Same gain | Stale gain
---|---|---|---|---|---
1 | .75 | .272 / .158 / .110 | 96.65% | 45.7% | 10.4%
2 | .75 | .272 / .161 / .111 | 96.52% | 38.9% | 11.2%
3 | .75 | .272 / .156 / .110 | 96.66% | 42.2% | 10.8%
1 | .95 | .444 / .319 / .252 | 92.39% | 29.1% | 7.3%
2 | .95 | .440 / .318 / .248 | 92.38% | 24.4% | 8.5%
3 | .95 | .447 / .318 / .249 | 92.39% | 25.8% | 7.2%

Preflight fixed versus adaptive analytic benchmark MSE .147 vs .075
and .277 vs .195. The analytic adaptive benchmark remains better.
Lower is an approximate paired 95% lower endpoint in MSE units from
64 block means, not uncertainty over training seeds. Adjacent donor
blocks in the cross-body exchange share boundary observations.
Sign reversal at the motor changed relative error by under 0.34%.
Cycling magnitudes among channels cost substantially more. See audit
JSON for fixed, reverse, magnitude and second-only interventions.
No evidence yet of knowing when to stop, general self-modeling,
transfer to contact physics or persistent development.

## Reproduce from root with PyTorch (CUDA for training)

    python -m experiments.private_sensing check
    python -m experiments.private_sensing run
    python -m unittest discover -s tests -p test_private_sensing.py

Run replaces audit JSON only. Exact equality is machine dependent.
The test checks saved summaries. No training trajectories are replayed.

## Prior art

- [Roy and McCallum](https://groups.csail.mit.edu/rrg/papers/icml01.pdf) future prediction error.
- [Konyushkova et al.](https://arxiv.org/abs/1703.03365) learning to select data.
- [Foster et al.](https://proceedings.mlr.press/v139/foster21a.html) sequential design by training a policy.
- [Primate sampling](https://www.nature.com/articles/s41593-019-0440-1) information before a movement.
- [Infant pointing](https://pubmed.ncbi.nlm.nih.gov/26568703/) information seeking in social interactions.

These motivate the question. No novelty or biological equivalence claim.
