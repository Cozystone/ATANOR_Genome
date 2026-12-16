# E02 · Plasticity during inference

[Local preregistration](https://github.com/Cozystone/ATANOR_Genome/tree/ca14019) · [Protocol](../../experiments/E02.md) · [Update code](../../atcu/plastic.py)

This is an isolated readout experiment, not a new ATCU result. A stream carries just eight mutable coefficients. They persist across observations within a stream and reset between streams. Evaluation uses no gradients. The learned slow rule is frozen at test time. It was trained with backpropagation on fresh streams. There is no transfer of fast weights into long-term knowledge.

## Outcome

No rule passed the registered gate, including on the two training similarities. All 4096 pairs per similarity were evaluated. The table shows mean squared errors for cosine .8. Columns are ordered by what was observed and when the predictor was queried.

| Rule | Old A after B | New B | Revised A | Unchanged B after revision |
|---|---:|---:|---:|---:|
| [Zero](frozen.json) |1|1|1|1|
| [Unit delta](delta.json) |1.048|0|0|1.788|
| [Learned rate](rate.json) |.677|.249|.444|.799|
| [Joint](joint.json) |.437|.268|.495|.464|

The learned rows average three initializations. Joint lowers interference on average at a cost to immediate revision. The third joint run had revision error 1.144 on A, worse than predicting zero. The two learned rules use a 98-parameter controller with one unused output in the rate condition. The frozen control has no prior predictive information. It is only a floor.

## Why a scalar rate is limited

For unit vectors a and b with inner product r, any weight update of the form Δw = c a satisfies Δprediction(b) = r Δprediction(a). No selection of the scalar c can completely preserve B and change A when r is nonzero. This is an exact limit of the **specified linear readout with a single update direction**. It is not an impossibility theorem for neural networks. The joint rule adds a component perpendicular to the current input. That relaxes the constraint but does not tell the system which other prediction to preserve.

The rule receives the product of prediction and observation, squared error and the current squared weight norm. These features and the two possible update directions are designed. The controller learns their coefficients. The observations are noiseless signed scalars. Changes and transient errors are not distinguished in this test. No physical agency or lifelong memory claim follows.

## Reproduce

~~~sh
python -m experiments.pairs
python -m experiments.e02 frozen
python -m experiments.e02 delta
python -m experiments.e02 rate
python -m experiments.e02 joint
python -m experiments.summary_e02 runs/e02
~~~

Use python -m experiments.summary_e02 without arguments to audit the archived data. Environment was Python 3.13.12 and PyTorch 2.11.0+cu128, CPU only. Each report contains all seeds and similarities. No weights or observations are serialized.
