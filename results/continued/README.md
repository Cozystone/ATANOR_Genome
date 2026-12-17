# Continuous development / Astra

[Registration abc7053](../../docs/SPRING.md). Same shared individual-risk model. Both arms train on matching 192-movement streams, switches sampled independently at 32-95 and 96-159. Each optimizer update spans 64 reaches. Carry retains numerical state and context across updates with detached gradients. [Segmented](../segmented) clears them. No reset during physical testing. Exactly 999 updates each. Earlier [short streams](../risk_shared_competitive) are descriptive only because their switch schedule, seeds for experience, and update count differ.

|Development|A hits|B hits|Early return|Late return|Old stable probe|A/B/return active shares|
|---|---:|---:|---:|---:|---:|---|
|Short|.8057|.8299|.7495|.8398|.9587|.534/.830/.820|
|Segmented|.8506|.8106|.7033|.8174|.6970|.922/.785/.792|
|Carry|.8365|.8415|.7095|.8499|.9453|.784/.921/.891|

0/8 joint in both. Carry improved forced old-direction retention and late B and return hits over segmented in all eight paired cells. Carry missed initial .75 share in four cells and .05 probe loss tolerance in six. All eight cleared the late B and return hit floors and margins against equal weighting. Only four cleared all three share windows. The registered worst-window improvement was not universal. No adoption or independent transfer claim. Two development seeds, repeated physical worlds. Early return remains weak.

With OMP_NUM_THREADS=1 run python -m experiments.long_exposure SEED NAME for seeds 1,2 and names continued, segmented. Run python -m experiments.modulate_run --continued then --segmented. Call experiments.modulate_compare.compare("continued","segmented"). Fixed controls matched. JSON follows the shared model.
