# E03 series · Where a plastic update points

[Protocol](../../experiments/E03.md) · [Rule](../../atcu/metric.py) · [E03-B](../../experiments/E03B.md) · [C](../../experiments/E03C.md) · [D](../../experiments/E03D.md) · [E](../../experiments/E03E.md)

## E03 · A limited positive result

With columns x, let C be the sum of xxᵀ **including the current input**. In its numerically supported eigenspace form

$$
g=C^p x,\qquad \Delta w=(y-w^T x)\frac{g}{x^Tg}.
$$

The slow parameter p starts at zero. Only errors on subsequent queries train it. For nonzero inputs the denominator enforces exact correction of the present observation. No credit for learning that property. The learned question is how to restrict the effect on other outputs. On the same E02 observations the three fresh training streams reached −.999710, −.999703 and −.999692. The analytic inverse control sets p to −1. The rule is an engineered family, not discovery of an inverse operation from unconstrained neurons.

| Method | Passed combinations | Interpretation |
|---|---:|---|
| [Delta](delta.json) |0/9|Fixed exponent zero|
| [Learned scalar rate](rate.json) |0/27|Same eigendecomposition, update parallel to x|
| [Learned diagonal](diagonal.json) |0/27|No cross-channel correlations|
| [Learned direction](direction.json) |27/27|One fitted scalar per training stream|
| [Analytic inverse](inverse.json) |9/9|Known solution, no training|

Each combination is one of three similarities and three set sizes for a single trained rule or deterministic control. The 27 combinations are not 27 independent models. At .80 with two cues, MSE on unchanged B after A changed was 5.97e−7 to 6.75e−7. All pair sign scores were 1. Across all direction cells the largest MSE was 1.87e−6. Outcomes were noiseless, signs independent, sets linearly independent, and each input was exactly repeated. Training used pairs only. The four and eight cue extensions shared no task labels with the model.

### Why the reference wins

For independent cue columns X with positive observation counts D, C = X D Xᵀ. The pseudoinverse satisfies Xᵀ C⁺ X = D⁻¹. Hence each update is orthogonal to the **other** cue columns, including on revisions. For two unit inputs a and b the exact correction direction for a is (a − r b)/(1 − r²). Its norm diverges as r approaches one. No linear readout can give two distinct values to the same input without context. Covariance statistics cost 64 scalars plus eight fast weights, versus eight alone in E02. C can reveal aspects of past inputs. This is fixed-size memory, not memory-free learning. The reference eigensolver costs cubic time in width. No edge deployment or novelty claim.

## E03-B · Does changing the representation suffice?

[Data](../e03b) · [Encoder](../../atcu/expansion.py). The learned sine map took mean absolute pair cosine from .80 to .100–.107. With ordinary delta writes it passed all three runs for pairs and four cues at .6 and .8. It failed on eight cues and at .95. A trainable signed threshold also passed the pair gate at .80, but at most .0002% of activities were exactly zero. **Separation passed, spontaneous sparsity failed.** Linear, untrained sinusoidal and rectification-only controls failed. The model spends 64 fast weights plus a slow basis. Results do not establish a hippocampal mechanism. See [Leutgeb et al.](https://pubmed.ncbi.nlm.nih.gov/17303747/) for biological context.

## E03-C to E · A failure and a partial repair

C transferred to 128 uneven exact observations of four irregular cues, but failed with .01 per-component Gaussian input noise. In D we learned a positive ridge term with the exponent frozen. The coefficient was fitted on length-eight streams with .01 noise. In E we normalized C by its trace before applying the ridge term and retrained the coefficient with the same examples. All three rules passed every checkpoint with clean data and .01 jitter in E, none passed .03. Unit damping failed. Numbers below use the **same** new 63601 test set, 512 streams. Each entry shows MSE at observation 128, over the three training seeds. Current and unchanged errors refer to clean canonical cues after one noisy observation of the reversal.

| .01 jitter | Current | Other three |
|---|---:|---:|
| [Sum, learned damping](e03_sum.json) |.3296–.3312|.00686–.00688|
| Mean, learned damping |.00594–.00603|.00741–.00747|

The criterion is .10 for both errors and .95 pooled sign accuracy at observations 4,16,32,64,96,128. At .03 the final revised error was .144–.146. Noise in the outcome itself was not tested. Neither the decision to write nor the reliability of a contradiction is learned here. No permanent consolidation, lifelong retention, autonomous behavior, or integrated ATCU test is implied.

## Reproduction

Python 3.13.12, PyTorch 2.11.0+cu128, CPU one thread per process. Protocol commits in run order were 869f0dd, 5d8c8c1, 04e44bd, 3ec267d, e11e361. These were committed locally before each run and pushed together. From the repository root run the commands below. Each run writes to runs/. Stored reports retain all evaluation cells. E03 and B metric triples are MSE, sign accuracy, mixed-sign accuracy. C–E history rows are observation index, current MSE, other MSE, pooled accuracy.

~~~sh
python -m experiments.stream
python -m experiments.e03 delta
python -m experiments.e03 inverse
python -m experiments.e03 rate
python -m experiments.e03 diagonal
python -m experiments.e03 direction
python -m experiments.e03b linear
python -m experiments.e03b frozen
python -m experiments.e03b rectify
python -m experiments.e03b wave
python -m experiments.e03b sparse
python -m experiments.e03c runs/e03
python -m experiments.e03d 62101 runs/e03
python -m experiments.e03d 62102 runs/e03
python -m experiments.e03d 62103 runs/e03
python -m experiments.e03e 62101 runs/e03
python -m experiments.e03e 62102 runs/e03
python -m experiments.e03e 62103 runs/e03
python -m experiments.baselines runs
python -m experiments.summary_e03 runs
~~~

Run python -m experiments.summary_e03 without arguments for archived results. The learned update is related to [orthogonal weight modification](https://www.nature.com/articles/s42256-019-0080-x) and [online least squares](https://arxiv.org/abs/2506.05233). No comparative advantage over those systems was tested.
