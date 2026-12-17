# Continuous sensory decisions · Astra
[Protocol](../../docs/EVERY_ENCOUNTER.md). Macro means over 2 eye seeds x 2 motor orders x 2 bodies. 128 simulated lives per cell. Orders share worlds. Each reach starts centered, gaze and object identity are not tracked between frames. Fast response weights and energy persist and update after every reach. Only a first-look estimate of expected error reduction controls extra observation. Its threshold was fixed from training. The sensor computes two frames for the whole comparison batch, so the image budget is logical, not measured energy. The three-command reach inherits a GRU and sign/magnitude assumption.

| source | selected far | matched | one | two | images | late A | late B | first return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| measured strip | .8626 | .8575 | .8449 | .8676 | 1.550 | .9589 | .8996 | .9406 |
| inferred from pixels | .8635 | .8585 | .8459 | .8684 | 1.550 | .9600 | .9006 | .9338 |
| inferred strip shifted across lives | .1752 | .1747 | .1720 | .1761 | 1.550 | .1998 | .1710 | .2346 |

**Viewing gate failed.** Advantage over matched masks is only .0051 with measured strip. **Sensory transfer passed** the separate mean gates. One shared predictor was supervised with the original 17-dimensional goal sensor during development. In pixel evaluation the picture is its only input. True bearing remains in rendering, contact scoring and viewer. Later movements also use proprioception. The shift affects only localization. No claim of unsupervised spatial discovery, live camera control or joint adaptation of slow weights. The original counts reproduced byte for byte with the new path disabled.

Use the [selective](../visual/selective/README.md) setup. Run python -m experiments.strip once. Run python -m experiments.every_encounter with no arguments, --pixels, then --pixels --shift for the three files ev, evpixels, evshift. The viewer can monitor the first selected arm. Each row contains far count, extra requests, four total and four far hit counts in table order. The command below prints the columns above and first and last four return hits as rates. Its pass flag is only for the viewing gate.

    python -m experiments.encounter_report results/encounter/evpixels.jsonl
