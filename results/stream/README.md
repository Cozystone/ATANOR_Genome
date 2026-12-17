# One-tick development · Astra

Six independently sampled learners, same initial zero coefficients.
Each carries its weights across 128 simulator resets, then another
128 with shuffled motor polarity. These are repeated bodies, not
continuous survival. No saved episode is fed back. Seeds share some
evaluation scenes. Development layouts were inspected repeatedly.

## What actually learns

[Code](../../experiments/contact_learner.py) predicts 69 sensory
increments and one whole increment from only the chosen torque.
The ATCU idea here is a fixed continuous Cayley lift of each input,
not the full ATCU cell. A direct affine path preserves torque magnitude.
The WEAVE idea is an inverse activity metric for residual updates.
The main 211 features share an inverse Gram block, while all 2,415
unordered sensory products share a diagonal approximation. The latter
are sensory pairs only, correcting the registration wording.
A normalized delta rule adds 70 local coefficients in mixed growth.
These learning rules are designed. The learned coefficients start at
zero. No GRU, episodic database, hidden polarity, movement script or
future simulator fork in training. This is an adaptive nonlinear
regressor, not evidence of a novel neural family.

The autonomous actor samples 16 continuous torques and ranks noisy
estimates of next whole change. Noise is independently drawn using
feature leverage, not a posterior draw of a shared function. This is
a designed exploration bias. The sensory product term is identical
for all candidate torques. Other sensory predictions are not rolled
forward by the actor. Sensory competence therefore need not improve
spontaneous feeding. Terminal sensory placeholders are excluded.

## Results

- Metric, 121346 nonterminal updates summed over six learners. Velocity
  MSE 0.00000994 vs copy 0.01837, image MSE 0.002279 vs 0.003160.
  Wrong command gives 0.06559 and 0.003074. Tracking MSE 0.001895
  vs random 0.060945. Six of six met the registered body checks.
- Tracking supplies an external velocity and ranks 64 sampled torques.
  Image stabilization separately asks for minimal next retinal change
  after 16 random steps. Only this scorer forks actual physics from
  identical histories. Neither target trains the actor. At 9300000
  next retinal change MSE was 0.001726 random, 0.001444 zero torque,
  0.000543 learned and 0.002942 inverted. After mixed growth the same
  layouts gave 0.000439 learned. All six kept this skill. This is
  single-step transfer, not autonomous visual attention.
- In separate fixed-body tests the old tracking MSE stayed within
  10% on 4/6 only. Seeds 1 and 5 regressed by 11.7% and 15.5%.
  The initial plasticity pilot with a mismatched residual was superseded.
- Integrated switch test at ticks 41 and 81, 24 lives per seed.
  Online reversal MSE on its first tick 0.11321, next nine 0.03019,
  last thirty 0.00173 vs frozen 0.93243. Removing slow learning
  entirely still gave 0.00177 late. Rapid adjustment mostly follows
  the built-in local learning rule. Late return missed the 10% margin
  on seed 3. Counts of trajectories shorter than 120 are 12 original,
  13 frozen, 2 online and 0 empty out of 144 each. Late means use
  available samples per life; no full retention claim.
- No targets, 192 new lives each, with learning enabled. Online
  35 good and 25 harmful contacts, slow only 31 and 37, random
  35 and 24. All died. No demonstrated autonomous advantage.

## Reproduce

From repository root with Python, NumPy and MuJoCo installed.
Use a fresh output directory checkout to preserve earlier runs.
For each seed 1 through 6 replace 1 below. Results are saved in
results/stream and checkpoints locally under runs. Use only the
continued checkpoints with stream_live. The live runner saves
a separate file for continuation between lives, not a physics snapshot.

~~~sh
python -m experiments.stream_growth 1 8600000 metric
python -m experiments.stream_change 1 continued
python -m experiments.stream_switch 1 continued
python -m experiments.stream_image 1 metric 9300000
python -m experiments.stream_image 1 continued 9300000
python -m experiments.stream_agency 1
python -m experiments.stream_live runs/stream_continued_1.npz 9500000 3 --view
~~~

After all seeds run python -m experiments.stream_report. Earlier
own/random, linear, quad, mean, joint, reversal, plastic and direct
files are development controls. The tests preserve disconfirming
results, including initial image prediction worse than copying.
