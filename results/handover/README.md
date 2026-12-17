# Mechanical handover · Astra

[Protocol](../../docs/HANDOVER.md) · [Analysis](../../experiments/handover_report.py)

Use the seq_conditioned and seq_within weights from earlier local development. From repository root run the following, replacing spring by slide or rigid. Add --within for the second model. Save stdout to results/handover/BODY_MODEL.jsonl where MODEL is context or within.

    python -m experiments.trust_run 27000 --frame --continue-motor --conditioned --ceiling --handover spring
    python -m experiments.handover_report

Native middle-body viewer uses python -m experiments.reach_world --view --spring (add --linear for slide). Visual targets are synthetic, control uses scalar displacement of the tip. Rigid sham also starts at rest on each exchange. Surface polarity and actuator law are stable. No controller reset or slow weight update in the natural branch. The two context interventions are evaluation-only. For each row the first count is all far opportunities, followed by pairs without/with Frame for natural, clamped, zeroed contexts. The main metric is the Frame column of each pair. The other learning paths remain active. Equal weight across two seeds x two drive gains, each with 128 worlds. All late B targets reachable. Paired copies are not independent worlds.

Model / middle body | First 8 | Late 32 | Clamped late | Zero late | First 8 back | Late 32 back | Adaptation
---|---:|---:|---:|---:|---:|---:|---
Context / rigid | .9905 | .9879 | .9884 | .9879 | .9910 | .9886 | sham
Context / spring | .8544 | .9081 | .7495 | .7812 | .9807 | .9880 | pass
Context / slide | .6703 | .7549 | .5027 | .5147 | .9628 | .9881 | pass
Within / rigid | .9910 | .9899 | .9895 | .9917 | .9916 | .9900 | sham
Within / spring | .8740 | .9074 | .7894 | .7314 | .9893 | .9907 | fail
Within / slide | .6335 | .7064 | .4899 | .4631 | .9770 | .9903 | pass

No absolute transfer pass. Context sham-adjusted late minus early and late minus clamp are +.0563 / +.1591 on spring and +.0872 / +.2528 on slide. Late slide by seed and drive is .9889 / .6397 / .9825 / .4085. Strong drive is a major failure condition. Context updates are causally useful here but may interact with other fast adaptation and subsequent actions. This does not establish an explicit body representation, learning from scratch on the new plant, or real hardware generalization. No independent replication bank opened.
