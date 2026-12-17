# Hidden through self-motion · Astra

[Registration](../../docs/SPRING.md) · [Transport](../../experiments/hidden_reach.py). The same visual activity is updated after each measured tip displacement d via h + d f(h,d), with a learned 18→64→64→17 SiLU network. Zero travel is explicitly identity. No location target or action label enters the loss. Fit final frozen Strip activity on static patches after three random rigid-family commands, 2000 batches of 256 per seed. The update receives exact signed scalar displacement. This scalar and the residual form are design assumptions. The visual state is 17 floats per tracked marker per variant. The whole motor and sensory system costs more.

## Reproduction

Requires local seq_varied and one-step remap weights. Run python -m experiments.hidden_reach. Evaluate python -m experiments.trust_run BANK --frame --continue-motor --conditioned --varied with --ceiling (rigid), --spring (spring), --spring --linear (slide). Store stdout as BODY.jsonl.

* 26000 plus --hidden-reach here. Retrospective preview from a logged start and path. Target texture is also used for the response forecast. Compare to existing transfer_varied files.
* 39100 without additions under ../hidden_reference. Repeat with --hidden-reach --stream-hidden under ../hidden_stream. Show an independent marker before intervening reaches. Update codes as movements occur. No stored path is used in this arm. The world retains the true target for scoring and fresh-view control. The current object cue remains available to forecast actuator response and has independent location. The marker only specifies location. No new model seeds.
* python -m experiments.hidden_reach_report verifies full uninterrupted counts, times, feasibility and paired denominators. The native viewer shows the uninterrupted controller, not the hypothetical test reaches.

Probes branch from the same live MuJoCo state and execute three frozen motor choices with actual motion feedback. Only the visual input differs. No branch changes the following life. The stale arm keeps the preview, shuffled uses another lane's movements within curvature parity, fresh renders again, single repeatedly applies the prior inverse remapper with reversed travel sign, learned uses Transport. Each row is [3 or 6 commands][all or in nominal field][n, physically possible, stale, shuffled, fresh, single, learned]. All starts count including unreachable and out-of-frame targets. 32 starts x 128 parallel lives x 2 seeds x 2 gears per phase and length, repeated measures, not independent subjects.

## Prospective contact rates

| Body | Phase | Commands | Stale | Shuffled | Fresh | Single repeated | Transport |
|---|---|---:|---:|---:|---:|---:|---:|
| Rigid | B | 3 | .2103 | .2052 | .6860 | .7089 | .6730 |
| Rigid | B | 6 | .1975 | .1582 | .6130 | .6212 | .5856 |
| Spring | B | 3 | .2568 | .2059 | .6277 | .6660 | .6070 |
| Spring | B | 6 | .1887 | .1561 | .5583 | .5840 | .5235 |
| Slide | B | 3 | .2391 | .1905 | .6138 | .6305 | .5938 |
| Slide | B | 6 | .1809 | .1451 | .5351 | .5452 | .5013 |
| Rigid | Return | 3 | .2188 | .2154 | .7791 | .8137 | .7647 |
| Rigid | Return | 6 | .2024 | .1608 | .7001 | .7165 | .6724 |
| Spring | Return | 3 | .2226 | .2008 | .7444 | .7865 | .7200 |
| Spring | Return | 6 | .1824 | .1510 | .6548 | .6796 | .6248 |
| Slide | Return | 3 | .2341 | .2040 | .7425 | .7692 | .7247 |
| Slide | Return | 6 | .1894 | .1567 | .6604 | .6721 | .6200 |

Both banks pass the registered hidden-location gate on cell means. The largest prospective deficit to fresh is .0404. The repeated one-step control wins all 12 aggregate rows, so retain the simpler existing remapper for further integration. Fresh vision can lose the object outside the field; it is a comparator, not a ceiling. No demonstration of voluntary recall, inferred odometry, full 3D tracking, identity maintenance or continuous deployment. Preview scheduling and retrieval are external.
