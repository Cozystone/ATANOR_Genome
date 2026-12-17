# Budgeted visual selection · Astra

[Registration](../../docs/SPRING.md) · [model](../../experiments/sensory_budget.py) · [two-channel environment](../visual_timing/README.md)

Given two preliminary looks at each channel, a 162-parameter network uses the two preliminary gate activations to choose one channel for two extra renders. The other channel gets no additional measurement. All selection arms use six visual samples per decision in this subsystem. This does not measure total sensory or wall-clock cost. Additional samples consume no simulator time. The cues and two channels are engineered.

## Training and evaluation

Run python -m experiments.visual_timing --four --budget after training both frozen visual timing gates and their upstream models. Training renders both alternatives on stationary sequences. For each candidate action the next state is (1-w) times the current state plus w times the prospective observation. The choice probabilities and gates depend only on current observations. Thus conditional on the rendered stream, propagating the mean and elementwise second moment of state gives exact expected squared prediction error over all discrete action paths. This avoids materializing 4096 paths per 12-step sequence. A unit test compares loss and gradient with exhaustive enumeration on four steps. This identity is specific to the affine stationary recurrence and does not establish optimal selection in physical control.

Run python -m experiments.trust_run 39300 --frame --continue-motor --conditioned --varied --mixed-reach --visual-timing --budget with --ceiling (rigid), --spring (spring), or --spring --linear (slide). Save stdout to BODY.jsonl. Score python -m experiments.sensory_budget_report. The selector acts before additional rendering. Trials have independently evolving physical histories and identical exogenous stimuli. Mixed counts follow [the continuous protocol](../mixed_reach/README.md), lanes random / learned / immediate / prospective / permuted choices / all-visible. Timing rows count prospective requests per selection lane. Same choice fraction in every step for learned and permuted. Same selector inputs across bodies. Two trained seeds x two gears, 128 lives per cell. Body results are correlated.

## Results

| Body | Window | Hidden random | Learned | Permuted | Visible learned | Visible reference |
|---|---|---:|---:|---:|---:|---:|
| Rigid | B | .5299 | .5661 | .5248 | .8180 | .8449 |
| Spring | B | .4958 | .5401 | .4961 | .7212 | .7572 |
| Slide | B | .4722 | .5013 | .4528 | .6878 | .7268 |
| Rigid | Return | .6075 | .6539 | .5953 | .9192 | .9542 |
| Spring | Return | .5879 | .6388 | .5789 | .8875 | .9118 |
| Slide | Return | .5717 | .6177 | .5627 | .8795 | .9032 |

| Body | Combined random | Learned | Always immediate | Always prospective | Permuted |
|---|---:|---:|---:|---:|---:|
| Rigid | .7932 | .8038 | .7936 | .7903 | .7936 |
| Spring | .7369 | .7506 | .7430 | .7355 | .7386 |
| Slide | .7205 | .7275 | .7227 | .7169 | .7184 |

Reject overall. The selector allocates 31.0% of requests to the prospective channel. Every pooled seed/gear cell beats both constant strategies, but spring and slide miss the required .01 mean advantage. Slide B misses .03 hidden gain vs random. Visible retention fails spring and slide B and rigid return. No evidence of voluntary stopping, autonomous gaze or learning from only the selected channel during development.
