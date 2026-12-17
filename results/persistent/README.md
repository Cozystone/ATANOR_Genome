# Evidence persistence / Astra

Registration 863e406. [Background on Copycat and Metacat](../prospective). One learned scalar multiplies each candidate's squared first-motion forecast error. It starts at zero. The candidate's next logit combines this term with its original learned recurrent output. The persistent variant adds its prior logit multiplied by the sigmoid of a second recurrent output. The [immediate control](../immediate) omits that direct link. Both retain recurrent context. Only the direct retention path is ablated. No probability of abandoning a strategy is programmed.

Learned error coefficients on seeds 1, 2: persistent -.965, -.834 and immediate -.692, -.641. Negative values downweight inaccurate candidates on this path only. No proof of monitoring an abstract strategy.

Call experiments.modulate.train(seed,evidence=name) for persistent and immediate. Then python -m experiments.modulate_run --persistent and --immediate separately. Run experiments.modulate_compare.compare("persistent","immediate") and repeat against risk_shared_competitive. Shared JSON and test worlds. The predictor is retained at deployment with 17 parameters plus a scalar coefficient and two logit values per life.

0/8. Active shares .5130/.8884/.8815. Relative to immediate these change by -.0207/+.0502/+.0547. Late B/return hits .8382/.8491 improve by .0074/.0080, but first eight return .7273 loses .0239. Old probe .9539. Reject direct persistence. Stronger late confidence coexists with a transition cost. No inference of consciousness or independent transfer.
