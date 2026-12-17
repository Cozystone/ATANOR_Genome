# E16 - Directional response and protection

Astra / [mechanism](../../atcu/response.py) / [life](../../experiments/e16.py) /
[old-set observer](../../experiments/audit16.py)

## Two decisions

**Network mechanism.** Can the learner anticipate how individual output
channels move, then reduce interference on earlier observations?
A directional pass requires lower squared residual than predicting zero
change AND swapping the two output predictions, separately on fast, slow
and combined changes in both worlds. For protection compare mean old-set
prediction error across 23 checkpoints within each life. Require lower
error in both worlds of at least five pairs. Means across seeds cannot
replace the pair gate.

**Capabilities.** Does the same individual retain two early material sets,
transfer to new examples of a latent law, and still meet E09-11? Use the
[E14 gates](../e14) on both complementary lives for five of six seeds and
beat the specified controls. No promotion on prediction alone.

## What the observer knows

Every tick the network sees how its own near predictions change after
a fast write. Every 135 ticks it also sees the slow change on a nine-tick
chunk. It estimates a shared response by normalized recursive regression.
It never receives protected task identities. In the audit only, a separate
observer evaluates 128 fresh random-action sequences of length nine on
the first set at each slow boundary after that set ends. It measures
the effect of the last nine fast writes and one slow change, factorially.
Two upstream predictions p and q and the scalar plastic read r are
computed before and after each proposed intervention. Predict the signed
two-output change from those intermediate changes, without the new final
outputs or world outcomes as inputs. This is conditional response
estimation. It costs extra forward passes and does not forecast blind
future loss as attempted in E15. The observer's first-set scores never
enter learning. The independent draws are not independent founders.

## Arms and limits

- [A/B/R](../../experiments/E16.md). A measures the dense E14A learner.
  B adds an online residual readout. Its input is the learned sensitivity
  of the chosen output to r times the current key. Like E03 a running
  inverse changes the direction. A centered interaction basis uses
  knowledge of the existing decoder. R swaps the output sensitivities
  only in the correction. It can create positive feedback and is a
  stress case, not the main baseline.
- [L](../../experiments/E16L.md) freezes the observer for scoring before
  the nine writes. B already learned from those writes at scoring time.
  L and B must otherwise agree exactly. They are not independent runs.
- [D/F](../../experiments/E16D.md) fit separate responses using all linear
  and quadratic terms in the nine upstream scalars without prescribing
  output signs. Both use lagged scoring. D substitutes the learned near
  derivative during backbone training. F keeps the native derivative.
  The actual forward predictions and far objective are unchanged.
- [Second group](../../experiments/E16rep.md) uses different existing
  E13 parents, not virgin training seeds. [K](../../experiments/E16K.md)
  freezes the population mean of the development observers to check if
  lifetime calibration adds value over inherited sensitivities.

The network does not discover the update algorithm itself. We supplied
the regression family, learning objective and an extra dense 152 by 152
inverse, about 181 KiB in doubles per life before other state. No replay
database, autonomous physical growth or wearable efficiency claim.
The older behavior tests are terminal. D versus F isolates a changed
gradient path, not all possible forms of slow plasticity.

## Results

Counts are paired passes out of six. Risk is mean first-set MSE, lower
is better. Direction is a squared-error test, not sign accuracy.

| Group | Arm | Direction | Risk | Transfer | Two sets | Legacy | All behavior |
|---|---|---|---|---|---|---|---|
|111|A|4|.015028|5|6|4|3|
|111|B and L|6|.014601|6|6|4|4|
|111|R|5|.171644|0|0|3|0|
|111|D|6|.014692|6|5|5|4|
|111|F|6|.014560|6|6|3|3|
|112|A|6|.014029|4|6|4|4|
|112|L|6|.013679|5|6|4|3|
|112|D|5|.013445|6|5|5|4|
|112|R|5|.018744|2|2|5|1|
|112|K|4|.013703|6|5|4|3|

L passed directional and old-risk gates against A and R in 6/6 then
5/6 pairs. This is limited to first-set random-action prediction.
D reduces pooled squared output-change error against zero by
56.8/68.7/64.2 percent for fast/slow/joint on development and
50.8/63.0/59.4 percent on the second group. D fails the protection
comparison against both A and F (0/6 development pairs). A already
passes the direction gate on the second group. L improves mean old
risk over A by 2.84 and 2.50 percent respectively. Against frozen K,
only 2/6 pairs favor L in both worlds. No reliable advantage for
online calibration. No behavioral promotion.

## Reproduce

Use trusted E13D parent files as in E14. For each seed S in 11101-6
run the first command. Then use the second command for 11201-6.
K reads the B files. Replace results/e16 with runs for local checks.

    python -m experiments.e16 S a b r d f l
    python -m experiments.e16 S a d r l k
    python -m experiments.summary16 results/e16 11101 a b r d f l
    python -m experiments.summary16 results/e16 11201 a d r l k
    python -m experiments.verify16 results/e16
    python -m unittest discover -s tests
