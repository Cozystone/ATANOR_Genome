# Gear, reachability and information / Astra

Frozen [both_moves](../both_moves). Registrations bc90b6d, 817a8da, dc1709a and 48d2017. New paired streams. JSON hits are counts out of 256 per lane per order. Only lanes 0 (natural) and 1 (evaluator rescales recurrent feedback after movement) are compared here. Other lanes use full writes. Do not run the usual adoption score on these lanes.

|Target magnitudes|Gear|Early return natural|Early rescaled|Late natural|Late rescaled|
|---|---|---:|---:|---:|---:|
|Common .695-.780|0|.5693|.5663|.7266|.7355|
|Common .695-.780|1|.8147|.8899|.9577|.9801|
|[Matched recoverability](../hard_range)|0|.5690|.5665|.7277|.7328|
|Matched recoverability|1|.5649|.5681|.7346|.7252|

On identical targets the original ordering reversed. Scaling gear 1 sensory motion down helped on these targets but did not meet the half-gap criterion. On matched recoverability the absolute early gap fell below .03 in both seeds. Do not attribute the original contact gap to sensory gain alone. These are different task distributions. This does not explain every difference in recall. The common probe uses gear 0 distance and the matched probe uses each gear's usual distance.

## Ceiling derivation

The first command precedes the independent target side. At rest the shared range allows zero first command then either direction. A pulse away from target cannot be undone on gear 0 but can always be undone on gear 1. On gear 1 a pulse toward target covers .9467 of the common range, below .95. The hard ranges (.62263-.77968, .82875-1) make a wrong pulse unrecoverable on both.

Give an ideal observer the stable signs and perfect target vision. Half the objects redraw their sign independently. For them a zero first command reveals no sign, so even the best second command succeeds at most half the time. A nonzero first command reveals sign but commits motion before seeing the target. For each first command take the union of reachable hit intervals across second commands, averaging over sides. Maximize separately for stable and volatile objects. In the hard range this yields .5 x 1 + .5 x .5 at rest. For carryover expand every interval by the worst residual displacement using the positive linear velocity response and 14 passive steps. Expected upper bounds are .75061 and .75084. Original targets allow .89693 and .85708 as upper bounds. These are population bounds under independent draws, not finite sample limits. Original gates remain unchanged.

Run python -m experiments.gear_audit GEAR for 0,1, repeat with --hard. Use --report instead of GEAR for summaries. Run python -m experiments.reach_ceiling for the bounds. Simulated rotary arm with geometric closure only.
