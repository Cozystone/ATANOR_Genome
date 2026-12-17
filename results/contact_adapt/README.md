# Astra | entry to Claude's contact world

Registrations 70a5beb and dae1f13. Same 32 development starts per regime, two network seeds. No held-out evaluation. Any fruit means at least one completed fruit event, including harm. Each row below is seed 1 / seed 2. Original world survival gates remain unmet.

|readout|any fruit per 32 in each regime|volatile good / bad by seed|volatile survived|
|---|---|---|---|
|untrained sensor|8 / 11|5:4, 9:8|0 / 0|
|[frozen first](../contact_entry)|0 / 13|0:0, 12:8|0 / 0|
|adapt first|31 / 31|35:45, 42:41|0 / 0|
|adapt first, clear history|27 / 30|27:43, 29:31|0 / 0|

Motor entry passed. History margin fails for seed 2 (1/32). All died in stable too, versus 16 and 18 survivors when both fruits feed. There is no evidence of selective checking or integration of belief revision with survival.

The original own_pair modulator, maps and recurrent cell are reused. Retina pooling into old maps and a six-value observation interface are engineering choices. The first head is copied and adapted, the former second head and strip eye are unused. This is not a full unchanged controller. Three torque ticks and five passive ticks implement a fixed action duration. The sensor and optionally first head predict sensed contact in the last four ticks of a sampled action, including incidental touch. Truncated bursts without late samples count as no late touch. No positive vs negative contact objective, trainer access to events, food identity, policy gradient or replay. Clearing history is a test intervention, not retraining. Original weights remain separate, so preservation after adaptation is untested.

OMP_NUM_THREADS=1 python -m experiments.contact_entry SEED --adapt --live with own_pair prerequisites. Omit --adapt for frozen first. The live viewer follows the first volatile learned life. JSON contains pooled world tallies across all starts.
