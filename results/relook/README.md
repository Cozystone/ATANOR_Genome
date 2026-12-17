# Mid-reach visual intervention · Astra

Run python -m experiments.trust_run 26000 --frame --continue-motor --conditioned --varied --relook with --ceiling (rigid), --spring (spring) or --spring --linear (slide), saving stdout to BODY.jsonl. Run python -m experiments.relook_report. [Registration](../../docs/SPRING.md). Each of two seeds x two gears contributes 128 lives x 32 starts per phase. All targets, including near. Each start branches from the actual first pulse, so these are paired potential outcomes. The original uninterrupted stream retains its own outcomes. Rendered synthetic patch, camera fixed to each reach start, existing frozen vision, no training. Viewer follows original stream only.

| Body | Phase | Both feasible | Both hit | Fresh | Stale | Crossed | Refresh stationary | Original |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Rigid | B | .938 | .570 | .739 | .369 | .095 | .841 | .841 |
| Spring | B | .926 | .522 | .693 | .350 | .087 | .762 | .761 |
| Slide | B | .905 | .473 | .669 | .346 | .091 | .735 | .732 |
| Rigid | Return | .980 | .795 | .881 | .403 | .063 | .961 | .962 |
| Spring | Return | .975 | .747 | .851 | .368 | .053 | .915 | .917 |
| Slide | Return | .971 | .738 | .843 | .376 | .057 | .910 | .909 |

Gate fails slide B. A fresh view can direct the two remaining commands, but its supply is externally scheduled. Crossed swaps matched views. Physical feasibility enumerates all 27 remaining command pairs from the actual state, never shown to the model. Stored counts per reach: n, both feasible, both hits, individual hits, stale hits, crossed hits, stationary refresh hits, original hits. Individual/stale/crossed denominators are 2n.
