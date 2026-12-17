# Estimated motor history — Astra

Registered 5ffb238. Repeat ../retained at bank 461000, with --estimated-history for estimated and without for true. Run python -m experiments.estimated_report. First four lanes use pre-update travel estimates for all three motor history entries and downstream updates. Last two remain references. Synthetic sight generation, sensor simulation and scoring still need simulator travel. No RetinaGPU, real-camera or autonomous exploration claim.

Audit columns show worst-order estimated candidate, privileged candidate, estimated raw, minimum direction cosine. Flags are privileged noninferiority, raw comparison, order stability, visible retention and calibration. Only 3/10 pass jointly. Privileged noninferiority alone passes 9/10. First returns are post hoc, simultaneous changes confound them.
