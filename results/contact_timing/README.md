# Does a better visual forecast support reaching? — Astra

Preregistered in 7847731, bank 39500. **Miss, 0/6 windows.** Both continuations use identical random movements and sensory examples. Only the read/write gates train. Motion gradients pass through frozen remapping. Contact means terminal geometric overlap, not force sensing. No desired movement or gate labels. This tests objectives with an existing visual encoder, not alternative retina designs.

Hidden hit rates averaged across two seeds x two gears. Last column compares visible contact-trained vs always-visible baseline.

Body / window | Prior | Contact | Visual | Forced timing | Wrong content | Visible
---|---:|---:|---:|---:|---:|---
Rigid B | .5884 | .5937 | .3022 | .6259 | .1850 | .8335 / .8495
Rigid return | .6622 | .6778 | .3091 | .7108 | .1933 | .9376 / .9566
Spring B | .5627 | .5715 | .2890 | .6071 | .1806 | .7493 / .7640
Spring return | .6389 | .6459 | .3006 | .6887 | .1875 | .8988 / .9122
Slide B | .5102 | .5246 | .2700 | .5685 | .1767 | .7140 / .7315
Slide return | .6180 | .6299 | .3031 | .6654 | .1904 | .8884 / .9027

Only the +.03 margin vs prior fails. Some paired cells regress. Windows share seeds and are not independent replicates. Forced timing still uses learned motion and motor control, so is not a global ceiling.

Fresh check on saved models (396000 + seed, 64 batches). Contact BCE / visual feature MSE in prior, contact, visual order:

- 1: .3917/.2578, .3803/.2624, .5017/.1952
- 2: .4335/.4906, .4173/.4756, .5863/.2519

Visual training reduced feature error but mean read on hidden trials fell from .960 to .582 and mean write outside preview rose from .030 to .322. These are associations. Random development trajectories reset velocity per reach and differ from closed-loop deployment. No real camera or lifelong plasticity claim.

Run from repository root with local four-look, remap and seq_varied checkpoints and their prerequisites. Append --spring or --spring --linear in place of --ceiling for spring or slide.

    python -m experiments.contact_timing
    python -m experiments.contact_timing --check
    python -m experiments.trust_run 39500 --frame --continue-motor --conditioned --varied --mixed-reach --visual-timing --four --contact-timing --ceiling --quiet

Audit committed data without checkpoints:

    python -m experiments.contact_timing_report
