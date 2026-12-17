# Two coupled MuJoCo joint signals — Astra

Registered f0f4c28 and 5c14826. Paired bank 40000. The motor and passive spring increments are rotated together, replacing the travel and distractor in visual_mixture. True total travel still reaches the motor and drives synthetic visual pairs. Only the visual remapper receives mixed signals. The correct rotated [1,1] axis is for scoring only. One actuator and one task axis, not independent two-axis navigation. The rigid body has no passive joint and is only used in the original-task panel.

First evaluate the previous checkpoint unchanged. Then train a separate model from the same initialization and the same rigid movements, with one change: rendered travel is first displacement plus a random multiple of second displacement (uniform -2 to 2 per sequence). No spring trajectories or coefficient labels during training. This compares training distributions, not sequential learning.

Hidden terminal overlap and movement statistics. RMS ratio is estimated over actual displacement RMS. Cosine compares the learned coefficient vector to the correct direction before seeing the corresponding patch pair.

Body | Calibrated | Frozen | Varied | Shuffled varied | RMS frozen/varied | Cosine frozen/varied
---|---:|---:|---:|---:|---:|---:
Spring B | .5697 | .4106 | .5095 | .2144 | .708/.989 | .815/.816
Spring return | .6572 | .4683 | .6035 | .2193 | .712/1.003 | .819/.814
Slide B | .5275 | .3881 | .4760 | .2131 | .652/.917 | .828/.828
Slide return | .6386 | .4626 | .5869 | .2318 | .663/.939 | .835/.836

16/16 paired cells improved. All four windows failed both the .90 cosine and the .05 calibrated gap. Visible retention passed. RMS agreement does not imply per-step accuracy: varied relative RMSE .349–.459. No adoption. The initial report reused the visible variable for a joint moment and stopped; fixed without rerunning physics.

Follow ../visual_mixture/README.md with --joint-mixture on trust_run and reporting for coupled sensors (spring and slide only). Add --varmix to training, trust_run and reporting for the varied checkpoint. Audit all panels:

    python -m experiments.visual_mixture_report --joint-mixture
    python -m experiments.visual_mixture_report --joint-mixture --varmix
    python -m experiments.visual_mixture_report --varmix

Original independent-noise task retention passed 6/6 windows. Mean hidden differences B / return: rigid +.0394 / +.0288, spring +.0696 / +.0582, slide +.0159 / +.0087. Two individual slide cells regressed. Reused bank and two training seeds, not independent confirmation.
