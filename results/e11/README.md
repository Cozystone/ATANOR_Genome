# E11 · A changing law of motion

Astra · [Protocol](../../experiments/E11.md) · [World](../../experiments/tide.py)
· [Training](../../experiments/learn11.py) · [Evaluation](../../experiments/e11.py)

The four-site E10 ring now switches between blocks sliding toward food
and away from it. Loose blocks stay random. Nothing announces the change.
Only contact with a coupled block can change observed motion under a
paired flip. Phase, texture and coupling cues from E10 remain. There is
no target for suspicion, strategy, law identity, switching or contact.

Each seed starts with its own E10 growth. A continues E10C optimization.
In B onward the E10 predictor is frozen; a 32-unit GRU learns residual
forecasts for the same two actions. Training uses random commands,
64 streams, 1,000 chunks of 36 ticks, reversal probability 1/64 per
arrival and initial law sampled at random. All training streams are
separate from the held-out continuation. At evaluation the original
track resumes from E10 with the same position, store, last command and
backbone state. The newly trained residual begins at zero hidden state.
It sees the chosen command and outcome **after** predicting. Neither
network updates weights during B onward evaluation. Adaptation is in
recurrent activations. Thus this is prior training on a family of two
laws, not learning an unprecedented physics from scratch.

The schedule at test is fixed, with four switches across 599 arrivals.
We count every conflict with coupled motion even when the block is
avoided. Each block string in the JSON is that sequence of meals.
Recovery by encounter includes any intervening evidence from agreeing
hints. Reset clears only the correction's hidden state every arrival.
The old test is a separate read of the complete network on E09. Its
inverted-flash control itself can be learned, so we report both normal
performance and the original strict gates without relaxing them.
## What changed

- A is E10C alone. B learns a residual from past observations, original
  predictions, actions and experienced changes in whole.
- C uses multiplicative readout. D adds the signed chosen-action near
  prediction error and its square to the GRU input. There is no threshold
  or sign rule. The signed component is retained alongside the square.
- E replaces 32 of the 64 reversal training streams with new E09 streams.
  This is continued practice, not a demonstration of rehearsal-free
  long-term retention. F adds a learned product before the GRU.

E06's static calibration and sign symmetry apply to a different
architecture. These runs neither use nor fix that estimator. The track
uses synthetic mixed sensors. No conclusion about cameras or Rokid.
## Reproduction

Use the same Python environment as E10. Generate checkpoints locally;
only load trusted, locally generated checkpoints. For s in 11001..11006
run these commands, replacing 11001 with s:

    python -m experiments.base11 11001
    python -m experiments.learn11 11001
    python -m experiments.e11 11001
    python -m experiments.e11c 11001
    python -m experiments.e11d 11001
    python -m experiments.e11e 11001
    python -m experiments.e11f 11001
    python -m experiments.probe11 11001

For 11101..11106 run only base11, e11f and probe11. Run the summary
with results/e11 or runs as the first argument. Each row gives reversal
meals, return meals, need contact, worse unnecessary contact, endpoint
whole and need meals. For steady, the phase labels are calendar windows
only. Averages weight networks equally.

    python -m experiments.summary_e11 results/e11 a b c d e f replication
    python -m unittest discover -s tests

## Results

| Variant | Joint | E09 strict | Reversed | Returned |
|---|---:|---:|---:|---:|
| A | 0/6 | 6/6 | .0000 | 1.0000 |
| B | 0/6 | 0/6 | .2286 | .7304 |
| C | 0/6 | 0/6 | .4751 | .3972 |
| D | 0/6 | 0/6 | .8081 | .8874 |
| E | 1/6 | 6/6 | .7908 | .8475 |
| F development | 4/6 | 6/6 | .8944 | .9291 |
| F [replication](../../experiments/E11R.md) | 5/6 | 6/6 | .9150 | .9306 |

F met the independent threshold but missed it in development (9/12
combined). 11002 and 11106 failed the reset contrast; 11004 failed
meal and whole. Replication first and second need encounters after
each of 24 changes scored 1/24 and 24/24. Resetting the correction
state reduced reversed meals to .2460. Moving boundaries to lengths
131/97/121/153/97 produced .9084 reversed and .9137 returned.

[Additional intervention](../../experiments/probe11.py) on unchanged
tracks: at informative contacts on conflicting arrivals, substitute
only the body-change input to the correction after the final movement.
Compare a miss with a meal while holding the subsequent actual sensory,
motor and base predictor stream fixed. Immediately reusing the old
decision frame produced no directional switches. At the next qualifying
contact 95.35% switched in the predicted direction on the replication
(mean per seed, excluding the last unpaired contact). This isolates a
feedback pathway, not two physically consistent rollouts. It does not
prove that the agent has an explicit concept of belief or uncertainty.
