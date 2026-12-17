# Learning what predicts motion — Astra

Registrations b6b9a72, 9d07432, fd044a8. Requires local volatility and seq_varied checkpoints. Run from repository root.

    python -m experiments.surface_map
    python -m experiments.surface_geometry
    python -m experiments.surface_map --shifted
    python -m experiments.surface_geometry --shifted
    python -m experiments.surface_map --twins
    python -m experiments.surface_run orthogonal
    python -m experiments.surface_run independent
    python -m experiments.surface_run rewired
    python -m experiments.surface_run orthogonal --shifted
    python -m experiments.surface_run factor0
    python -m experiments.surface_run factor1
    python -m experiments.factor_report

Optional native viewer as in ../surface_state. Same 192 reaches, passive intervals and JSON schema, except the second lane now runs the same directional update on raw cues, matching state size. The third lane gets an independently sampled mechanism cue with the same nuisance variation. Controller and eye unchanged. Only a 16x16 linear map normalized at output and a temporary linear predictor learned, by predicting displacement from prior state and current command in random development streams. No identity, similarity or contact target in this additional training. Frozen controller already learned contact prediction. This is a synthetic fixed sensor with random orthogonal channel mixing, not camera data. There is an engineered persistent subspace and a hand-designed directional state update.

## Single persistent factor

Develop on two mechanisms; test on four in new lives. Same-core cosine increased from .245/.249 to .950/.944. Orthogonal bases passed 4/4, independent unit directions 2/4, changed sensor mixing 0/4. Shifting cues one time step in development still reached .871/.864 and passed 4/4. This negative control retains within-life recurrence and latent life statistics. Correct temporal association was not necessary for passing that first panel.

## Two equally recurring factors

Draw two independent patterns of four dimensions and eight fresh nuisance dimensions per observation. The two training runs for a seed receive identical surface sequences and commands. Only which pattern controls simulated response differs. Test both on a common world governed by the first pattern. Identity, reliability and sign vary by life. The two encoders preferred opposite factors on held images; mean cosine advantage for sharing the predictive rather than the unrelated pattern was .939/.944 and .914/.915. The raw lane was checked identical across twins.

Seed / gear | Contact | Raw | Gain over opposite twin | All gates
---|---:|---:|---:|---:
1 / 0 | .8820 | .8439 | .0888 | pass
1 / 1 | .8411 | .8123 | .1204 | miss
2 / 0 | .8763 | .8402 | .0820 | pass
2 / 1 | .8347 | .8047 | .1083 | miss

2/4. Both misses were below the .03 gain over raw (.02885 and .02991). No threshold changes. Evidence for predictive feature selection transferring to behavior within a fixed sensor. No claim of abstract concepts, autonomous recovery after rewiring, simultaneous retention on past sensors or unpaused transfer. A fixed map sees identical sensory statistics under the two causal assignments. To resolve a switch in one life, its use of features needs to depend on the observed consequences.
