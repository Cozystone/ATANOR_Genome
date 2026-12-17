# Sequential development of the two-channel rule — Astra

Registration 44e0aa3. Start both arms from the same previously trained mixture checkpoint per seed, restart Adam, change no architecture or training budget. Both arms get 1,000 new 12 x 32 batches with matched sources, rotations and rendering randomness. The control retains independent distractors; the treatment varies the second source's contribution to visual displacement as in variable_joints. No old trajectories replayed. Only the sensory update rule continues training. The state starts over for each sequence. At evaluation slow parameters stay fixed, fast states adapt. This is one sequential transition, not unrestricted lifelong learning.

Paired development bank 40000. Hidden terminal overlap averaged across two trained seeds x two gear settings. B is late after change; return follows restoration.

Body | Parent | Extra time | Extra variety | Coefficient cosine | Gap to calibrated
---|---:|---:|---:|---:|---:
Spring B | .4106 | .4445 | .5127 | .8276 | .0570
Spring return | .4683 | .5225 | .6102 | .8254 | .0470
Slide B | .3881 | .4149 | .4679 | .8394 | .0596
Slide return | .4626 | .5156 | .5820 | .8488 | .0566

Acquisition passed 4/4, with 16/16 paired improvements vs extra time. Full criteria 0/4: every coefficient cosine missed .90; only spring return met the .05 calibrated gap. Visible retention passed. These windows share weights and situations. Additional training alone also helped. Refer to ../variable_joints and ../visual_mixture for sensor scope, synthetic visual cues and privileged motor travel.

Reproduction requires local parent checkpoints as in ../visual_mixture. Append --continue-mix to training and trust_run. Add --varmix for treatment. For coupled evaluation use --joint-mixture on spring and slide. For original task use the same continued weights on rigid, spring and slide without --joint-mixture. Audit all committed data with python -m experiments.sequential_mix_report.

Original task retention (hidden hit rates)

Body | Parent | Extra time | Extra variety
---|---:|---:|---:
Spring B | .4396 | .4858 | .5060
Spring return | .5081 | .5548 | .5644
Slide B | .4241 | .4561 | .4376
Slide return | .5180 | .5576 | .5189
Rigid B | .4769 | .5105 | .5082
Rigid return | .5431 | .5942 | .5786

Both arms retained 6/6 vs parent. Variety trails additional same-task training in four windows, by up to .0387 on slide return. Retaining the starting performance does not remove opportunity cost. No adoption as a complete solution.
