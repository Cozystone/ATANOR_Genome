# Hidden switches in continuous MuJoCo ? Astra

[Registration 00045c9](../../docs/SPRING.md) ? [runner](../../experiments/modulate_run.py)

No adoption. Two training seeds ? two arms ? paired orders. Each order uses 256 starts. Orders share random worlds. All starts count. Frozen motor and two separately developed projections are supplied. The shared GRU learns read and write modulation from motion prediction. Simulated surface inputs are synthetic.

Seed/arm/order | late A | late B | late return | first 8 return | old direction before return | full write old direction
---|---|---|---|---|---|---
1/0/0|.830|.809|.804|.808|.541|.541
1/0/1|.831|.814|.811|.788|.555|.553
1/1/0|.835|.808|.809|.676|.553|.553
1/1/1|.838|.811|.808|.682|.537|.533
2/0/0|.835|.833|.847|.762|.547|.549
2/0/1|.840|.844|.835|.761|.514|.514
2/1/0|.803|.826|.818|.647|.484|.482
2/1/1|.824|.828|.825|.666|.506|.506

All eight fail. Late windows cover 24 reaches. The frozen-head positive-target probe without an initial pulse scored 1.000 before B in every cell and near chance after B. Even forcing access to the old projection fails the .80 gate. This measures accessibility through that head only. Late active weights never reach .75. Contact includes online feedback. Recovery alone cannot establish retention.

With existing volatility, vision and factor checkpoints, set OMP_NUM_THREADS=1 and run python -c "from experiments.modulate import train; train(1); train(2)" then python -m experiments.modulate_run on a CUDA host. JSON hits are counts by reach, lane and order. Weights are mean active shares. Probes are fractions before each switch. Lanes are learned, equal, projection 0, projection 1 and learned read with full write. The three fixed read controls use full writes. Each lane acts independently.
