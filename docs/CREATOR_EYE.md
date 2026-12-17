# Creator retina transfer
Use pinned public source cc49e270, no relief, no previous trained weights from Creator. Screen before motor adoption. Compare full-frame 16x16 vs equal mean of five area-scale embeddings using the same trained eye and images. 192x192 dim grayscale RGB, unaligned moving 48x48 patterns, random background and noise. Measure first return sign after 16 A and B rounds with known unit pulses (evaluation only), 64 lives per seed, no return writes. Require >=.90 and >=.05 gain over global for 5/6 to port fusion. Costs include all retina channels. Do not claim motor success from this screen.

## RGB stream integration by Astra

Use a local clone of https://github.com/Cozystone/ATANOR_The-Creator containing cc49e270. The adapter verifies the pinned source digest before loading it. No weights or external video required.

    from experiments.creator_eye import CreatorCamera
    eye = CreatorCamera(repo, 1, 192, 192, device="cpu")
    channels = eye(rgb_frame[None])  # uint8 RGB, HWC, contiguous
    # Only on episode boundaries
    eye.reset([0])

Keep the same instance across frames. The 27 channels preserve all five RGB area views and four RGB peak views. Original motion-driven gaze remains active, learned relief is disabled. For OpenCV convert BGR to contiguous RGB first. Test with CREATOR_REPO set to the clone path and python -m pytest -q tests/test_creator_camera.py.

The six rows in results/visual/retina.txt total 1191/1536 outer vs 1021/1536 averaged. Averaging lost on every seed. See SCALE_EYE.md for learned fusion. The stream adapter is optional. Output parity does not establish improved behavior or real camera robustness.

## Creator 58aebd8 update
Fetch Creator origin before running. CreatorCamera now verifies 58aebd8, with newborn mode explicitly opt-in. Historical retina(repo) screens retain cc49e270. Call CreatorCamera(repo, 2, 192, 192, newborn=True) then eye(batch, seconds=simulation_time) with increasing seconds and actual camera FOV supplied at construction. The caller must pair eye.sensor.head_turn_start and head_turn_end for real head commands. Expose before and after grayscale images only after the turn. A gaze reset preserves body calibration. Instantiate a fresh camera for unrelated bodies.

Tests cover legacy parity, large contrast transients, latency, body isolation, a synthetic eight-pixel horizontal shift, subsequent precompensation and cancellation of a blocked turn. An initial 20x20 patch did not trigger the expected jump, so the positive fixture uses a larger region. This upstream calibration rule is engineered and cannot count as learned internal world updating by WEAVE. Choice scores, voluntary head motion and attention are not wired into the motor policy.
