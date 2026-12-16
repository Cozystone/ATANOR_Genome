# E04 · Changing representations and fast plasticity

**E04-K passed on this synthetic benchmark.** Six new seeds (65001–65006), each
tested in two orders and two separately trained worlds. All 24 fits passed,
not 24 independent seeds. [Protocol](../../experiments/E04K.md) ·
[World](../../experiments/collision.py) · [Probe](../../experiments/e04k.py) ·
[Training loop](../../experiments/e04f.py). Developed and tested by Astra.

## What changed

The slow model predicts an eight-dimensional sensory endpoint after supplied
commands. It learns a moving orthogonal frame R, rotates in a learned plane
per action, and can suppress one learned direction per action. In K the
suppression is min(1, |a|) with the right derivative at zero. No command
is designated as destructive by the model. This is a designed inductive bias.

Use the predicted endpoint h Rᵀ as the input to E03-E, never the true
endpoint. For a pure basis change T = R_oldᵀ R_new and row features,
h_new = h_old T. Moving a column readout to T⁻¹w and its accumulated
second moment to Tᵀ C T preserves predictions. Trace normalization and
spectral powers commute with orthogonal changes, so using decoded predictions
directly is equivalent here. The largest K score difference between explicit
transport and this simpler approach on the original probe was 3.82e-16.
This cannot undo a wrong motion prediction. It assumes a stable sensor frame.

## Test

Both phases use all four commands, two six-dimensional input subspaces sharing
four dimensions and one stationary law. Each phase trains on 1,000 fresh
batches of 128 sequences of length 1–5. The mixed world replaces one rotation
by a projection. No replay or phase ID. Fast weights hold eight coefficients
and 64 second-moment entries per stream. Three E03-E parameter pairs are
reused cyclically. The update family is engineered, with power and damping
learned previously. The signs are synthetic observed outcomes, not actions.

In 512 parallel streams write two associations after A, read them without
feedback every 250 B updates, then add two B associations and reverse one A
outcome. Check all four after addition and revision. Intermediate evaluation
writes do not persist. K adds independent streams with identical starts per
pair and randomized command order. Write from one command and read via two
from another view. The world constructs matching endpoints using reversible
commands only. The learner never sees the construction. Projection is tested
separately. All original [gates](../../experiments/E04.md) and the
[mixed test](../../experiments/E04H.md) apply, with at least five paired seeds.

| K measurement across runs | Result |
|---|---|
| Original old-cue relative hidden displacement | .168–.319 |
| Residual after frame alignment | .007–.068 |
| Final five-step angular accuracy on A and B (within 30 degrees) | 100% on 2,048 cases per group per fit |
| Projection error relative to copying | .00048–.00592 |
| Worst path-transfer item sign accuracy / MSE | .99805 / .01178 or better |
| Drop first query command | 0/24 passed path gates |
| Uncorrected hidden readout on original probe | 0/24 passed joint gates |

The two controls answer different questions. Dropping a command breaks the
path test. Raw hidden reads fail the original test. Neither proves a unique
mechanism. The original test alone can be solved from inputs (J, 6/6).

## Failed attempts and comparisons

- Initial untied model failed acquisition. B moving frame lost A. C transported
  every command (2/3). D transported dormant commands (3/3) but phases used
  different commands. E shared commands (3/3 local, 2/3 all). Local transport
  never triggers when every command is present.
- F replicated in both orders for only 4/6. G removed contraction and passed
  6/6 on reversible motion, versus 4/6 base on the same seeds.
- H isometry failed mixed 0/6. Clipped suppression passed both worlds 4/6.
  Two failed projections had zero suppression. Base passed mixed 6/6.
- I folded suppression fixed those two diagnostic cases (relative errors
  .00055 and .00020) but on independent paired seeds passed 5/6, tied with
  base and below clipped 6/6. No evidence of superiority. K used folded as
  registered, with no K head-to-head architecture comparison.

This is one A-to-B transition with four associations in eight dimensions,
mostly coordinate drift, fixed sensor channels and disjoint rotation planes.
No policy, real camera, indefinite retention, or arbitrary nonlinear drift
claim. A useful next falsification is repeated overlapping changes with
interleaved fast writes and a strong unmodified ATCU comparator.

## Reproduce from repository root

Run the archived audit or regenerate K. Each seed writes both worlds to runs/.
The full summary expects F through I and K files together.

```sh
python -m unittest discover -s tests
python -m experiments.summary_e04
python -m experiments.collision
python -m experiments.e04k 65001
```

Repeat the last command through 65006. Earlier drivers in order (Python):

```python
import subprocess, sys
def run(name, *args):
    subprocess.run([sys.executable, "-m", "experiments."+name, *map(str,args)], check=True)
run("e04")
for mode in ("moving","static"):
    run("e04b",mode)
from experiments.e04b import experiment
from experiments.shared import Shared
experiment("e04c",True,True,64400)
experiment("e04d",True,"local",64500)
experiment("e04d_reference",True,False,64500)
experiment("e04e_local",True,"local",64600,Shared)
experiment("e04e_all",True,True,64600,Shared)
for s in range(64701,64707):
    run("e04f",s)
    for arm in ("base","isometry"):
        run("e04g",s,arm)
    for arm in ("isometry","learned","base"):
        run("e04h",s+100,arm,"mixed")
        if arm != "base":
            run("e04h",s+100,arm,"reversible")
    run("e04i",s+200)
    run("e04k",s+300)
run("e04j")
run("summary_e04","runs")
```

Related work on [semantic drift](https://openaccess.thecvf.com/content_CVPR_2020/papers/Yu_Semantic_Drift_Compensation_for_Class-Incremental_Learning_CVPR_2020_paper.pdf)
and [self-healing codes](https://pmc.ncbi.nlm.nih.gov/articles/PMC8851551/)
motivates separating representation change from readout failure. These are
not direct replications or evidence of biological innateness.
