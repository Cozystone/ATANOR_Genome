# Unseen signed sensor gains — Astra

Registered f5885ed and 091ce72. Two seeds x two gear settings, bank 39900. Same task as visual_polarity, with additional sensor scales. Train on 0.5, 1, 2; test 0.625 and 1.6 balanced per sign and parity, swapping scales while reversing polarity at reaches 64 and 128. This is interpolation with unannounced changes. Only the visual travel channel is corrupted. The motor receives true travel. Synthetic extra patch pairs are generated from realized MuJoCo movement, with matched random draws across adaptive lanes. Updated weights apply only to future moves.

Hidden hit rates

Body | Calibrated | Raw | Sign training | Scalar gain training | Evidence | Shuffled evidence
---|---:|---:|---:|---:|---:|---:
Rigid B | .5864 | .2512 | .3725 | .3751 | .4991 | .1889
Rigid return | .6743 | .2720 | .4142 | .4149 | .5870 | .2074
Spring B | .5507 | .2530 | .3622 | .3696 | .4616 | .2044
Spring return | .6557 | .2681 | .4000 | .4053 | .5389 | .2135
Slide B | .5276 | .2373 | .3447 | .3468 | .4304 | .2004
Slide return | .6464 | .2638 | .3921 | .3983 | .5319 | .2033

Scalar gain training missed transfer 0/6. Evidence met transfer 6/6 but full criteria 0/6. All 24 paired cells improved over scalar training; these share seeds and worlds. Pre-movement mean absolute effective gain error (absolute value of weight times signed gain minus one) fell from .470–.498 to .173–.221. Visible retention passed. The hidden gap to calibrated remained .087–.117, exceeding .05.

Evidence uses a **designed scalar least-squares estimator**. The visual projection and decay are learned from reconstruction, the ratio of decayed cross-products to decayed input energy is specified. No sign or gain target. The comparison changes update family and parameter count, not just memory size. No general rule discovery claim. Tiny nonzero movements can make the ratio unstable. This is a diagnostic reference, not a core replacement.

Use prerequisites of ../visual_polarity/README.md. Add --gain for training, trust_run and reporting, change bank to 39900. For evidence additionally append --evidence to all three commands. The report checks exact agreement of unaffected control counts between panels.

    python -m experiments.visual_polarity_report --gain
    python -m experiments.visual_polarity_report --gain --evidence
