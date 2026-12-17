# Transfer to compliant bodies · Astra
Bank 26000. No retraining or per-body calibration. Evaluate original curved, seq_conditioned and seq_within (all with Frame) on rigid rotor, sprung coaxial rotor and sprung linear carriage. Same goals, images and signs, continuous state, no command delay. Tip displacement replaces rotor displacement. Only the environment maps the original relative target to the respective coordinate. This is scalar task-space transfer, two mechanical DOF with one actuator, no independent multiaxis control. Sphere overlap at closure. Rest preflight python -m experiments.spring all 1001 goals reachable, random menu .165-.210. Verify linear response ceiling against simulation with initial deflection and velocity.
Use all far trials, compare late full B, first eight B and return. Require late >=.75 on each new body and <=.05 loss vs same weights rigid, >=.90 late return, and >=.95 physically reachable in actual late trials. To claim benefit over original require >=.05 late gain on each new body with <=.03 loss on rigid. TRUST reported independently. Evaluate both drives for both seeds. No selection among bodies.

## Varied rigid development under changing laws · Astra
Evaluate unchanged seq_varied on the same 26000 bank against seq_conditioned. Existing SPRING gates remain fixed. Also require >=.05 late gain vs context on both new bodies, <=.03 loss on rigid for variation-specific benefit. Log polarity agreement of first motor forecast and experienced displacement, first-pulse command magnitude, conditional contact by forecast agreement, and absolute endpoint error on all far full-conflict attempts as diagnostic only. Inspect both curvature directions separately. Zero forecast counted as no agreement. Contact given correct forecast is not an intervention. No body handoff during this test.

## Passive-motion counterfactual, diagnosis only
Frozen varied, same worlds. At each start branch the simulator for three ticks with zero force. Subtract this displacement only for updating the visual response estimate, response RMS and Frame correction. All contact heads, motion GRU, traces and scores still see real motion. Privileged simulator state cannot be deployed. Require +.05 late full B on both compliant bodies with <=.03 loss rigid to prioritize learning this decomposition. Separately report early and late changes by curvature. Do not count diagnostic as success.

## First command coverage · Astra
Starting from seq_varied, freeze everything except a zero-initialized first-head gain from existing context. Draw the first command uniformly from existing candidates during development, let the two frozen later heads finish. Fit only observed final contact, no oracle trajectory. Extra 4000 updates per seed, no claim of equal training budget. Compare against exactly the same checkpoint with this modulation absent, bank 26000 and identical SPRING settings. Require +.05 late B on both compliant bodies, at most .03 loss rigid late B and .03 loss late return on any body, no early B loss over .03. Existing gates still apply. No uncertainty calibration claim.

## Single-command forks · Astra
Frozen seq_varied, 26000, far full conflict Frame, late B 96:128. At each of the three real prefixes independently replace just that command with every option and run the same controller thereafter, never feeding branch results back. Verify top choice reconstructs the actual contact and the complete unmodified hit series matches reference. Measure rescue (any success minus original) and rank discrimination (fraction of mixed-outcome candidate sets where a successful command outranks a failure, averaged per set, ties half). Equal cell means. Prioritize a decision for rank learning only if rescue >=.10 and discrimination <.80 on both compliant plants. Otherwise inspect errors common to all choices. No oracle deployment.

## Experienced contact · Astra
Frozen seq_varied plus one online residual readout on the first head. Raw penultimate activity as key. Unit prior precision, single Bernoulli curvature update for the actual action per reach. No coordinate, fork, label for alternatives, reset or training change. Predicted benefit from contact evidence, but old precision may block reversal. Compare against identical varied checkpoints without this path. Same bank 26000, full conflict far. Require +.05 late B both compliant, <=.03 loss rigid late B or early B/return any body, plus SPRING gates. Report how often the added path changes the first choice on encountered histories, and paired pre-contact Brier error against frozen logits on the same chosen action (not a policy estimate). If choices almost never change (<.05 late on both), reject this readout as behaviorally weak even if calibration improves.

## Learned contact update · Astra
Reuse coverage development (4000 reaches x 512, rigid family, random first command and frozen continuation). Freeze all seq_varied tensors. Train a 16-unit GRU to generate residual first-head output weights from executed penultimate activity, motion history and contact. Truncate after each 16 reaches, carry state across blocks. Learn only from future executed contact prediction. Paired twin initialized identically sees zero instead of contact as an input throughout training and test. Both predict contact. No branch outcomes. Evaluate 26000 same as coverage. Require late B +.05 over varied on each compliant plant, no loss >.03 for rigid late or any early/return, existing SPRING gates; require +.02 late on both over twin to attribute benefit to touch. Check first-reach identity and report same-choice calibration. No extra runs on failure.

## Common and differential credit · Astra
Test whether preconditioning the update toward action differences helps. Same coverage draws, 4000 x 512, paired identical initialization, learned-contact GRU and one extra bias-free 16 to 64 projection in BOTH arms. With command activations x and their within-menu mean m, add a history-dependent logit correction u·m + v·(x-m) vs u·m + v·x. Same function class via linear reparameterization. Both observe executed contact only. This tests gradient allocation, not new information or policy supervision. Bank 26000. Require +.02 late B over paired uncentered on both compliant bodies for attribution. Keep gain, retention and absolute SPRING gates unchanged. Reject this branch if attribution fails.

## Mid-reach visual intervention · Astra
Frozen seq_varied, bank 26000. On every Frame full-conflict reach in 96:128 and 160:192 copy the actual state after command one. Two targets at .75g ± .25 (within image, disjoint contact zones) share texture, illumination, noise and history. Render using the original reach-start camera. Deliver fresh frozen Strip features for decisions two and three, keeping measured motion. Cross the two views, keep initial view, and refresh a stationary goal as controls. Score both-branch success over ALL pairs (stale ceiling zero), marginal hits and conditional physical feasibility after the actual first command. Require both-branch success >=.50, marginal advantage >=.15 over stale and crossed, stationary loss <=.03 in each body and phase. If both-branch feasibility <.50 identify an authority limit before interpreting neural failure. Verify full original scores unchanged. This is an externally scheduled view, not learned gaze or egocentric remapping.

## Moving eye · Astra
Same relook starts. Translate the camera with the tip after command one. Frozen Strip now receives the new view alone (possibly cropped). Train one residual MLP per vision seed to reconstruct initial visual activity from later visual activity and sensed displacement, only on stationary objects in the existing varied rigid family. No training on goal jumps, compliant mechanics, contact, alternative labels or coordinates. Compare raw moving eye and shuffling the remapper displacement across lives (motor history untouched). Demand +.05 marginal contact over both controls on each body B, preserve fixed-camera stationary refresh within .03, and prior paired gates; failure of any blocks adoption. Report all starts including lost views. This is short-time visual registration, not autonomous gaze.

## Hidden through self-motion · Astra
In paired simulator branches, preview a static target just before one or two intervening reaches. The target offset at preview is sampled independently of those reaches. Replay their measured tip displacements (three commands per reach) from the actual uninterrupted Frame stream into a 17-float recurrent visual code. Feed the resulting code to the frozen three-command motor at the next start. Same texture forecast across branches; this tests location only, not remembering identity. Reconstruct preview time from the logged trajectory for scoring. No explicit summed travel in the learner. Develop on three-command rigid trajectories by predicting the next visual feature at the end, test six as extrapolation. Compare stale, shuffled motion, fresh view and repeated one-step visual remap (sign reversed to match its training convention). Use all starts in late B and return on 26000. Report target outside nominal image and feasibility. Require +.10 contact over stale and shuffled, within .05 of fresh at both lengths, each body and phase. Report conditional diagnostic for targets still in frame separately. Success does not imply autonomous gaze, self-initiated memory or persistent object tracking.

### Prospective replication
Fresh bank 39100, same two trained seeds, keep thresholds. Render an independent location marker before each intervening reach. Stream three or six measured deltas into its code as they arrive. Marker texture and offset independent of the current object cue, which still predicts actuator response. Probe both delays in parallel copies, no past motion storage. Separately run unmodified stream for identity checks. These branches do not alter subsequent control. Do not claim the three-step model superior to the repeated one-step control.

## Mixed continuous life · Astra
Bank 39100 matched to hidden_reference. Keep all 192 reaches and the entire motor, association and physics history of each of six independent lanes. Full conflict Frame in all lanes. At a random phase per life every fourth reach previews an independent location marker. After six self-selected commands the following reach actually targets that fixed world marker. Other reaches use the usual visible targets. A separate surface cue remains available. Compare stale, repeated one-step remap (primary, per previous outcome), shuffled motion, fresh marker, Transport, and original all-visible lane. No selection on distance or reachability. Require primary hidden hit >=.10 above stale and shuffled and no more than .05 below fresh in late B and return per body. Require visible contact loss <=.03 vs all-visible on matched visible starts in both windows; report immediately following hidden starts separately. Verify all-visible far counts exactly against the old Frame bank. Test scheduled use and consequences only, not voluntary encoding, timing or identity recall.

## Learned timing from paired images · Astra
Bank 39200. Same continuous six lanes, independent marker per life. Random hidden delay 1–3 reaches and 1–3 intervening waits after use. In each of two visual channels two looks depict either a stable patch with independent rendering or unrelated patches. Stable prospective image predicts a later location, stable immediate image predicts a current location. On hidden trials immediate looks are unrelated. No blank frame, step, target coordinate, schedule or hand-set threshold to learned gates. Train on stationary sequences to predict a subsequent visual reveal through a fixed 17-float visual recurrence, two learned scalar gates and the existing frozen motion remap. No gate targets. This is an engineered two-channel task with designed write and read pathways. Compare stale oracle-timed, learned, learned with phase-independent motion donor, forced timing with motion, learned with shuffled prospective content, and all-visible. Use all starts in late B and return. Require learned hidden >=.10 above stale, motion and content controls, within .05 of forced, and visible loss <=.03 vs reference in every plant and window. Report timing gates by event post hoc. No retuning.

### Four-look comparison
First pair misses timing and retention. Repeat identical gate architecture, data schedule, step count, targets and motion. Add two extra looks. Average the two pairwise absolute differences before the shared gate network. Both pairs refer to the same underlying patch on stable channels. On unstable channels redraw the extra pair independently. Original value path unchanged. No new parameters. Require original gates and +.05 hidden over two-look on every body and window. Additional sensing cost is real. Test on 39200 as an exploratory contrast.

## One extra pair · Astra
Freeze two- and four-look gates. A shared 2→32→2 selector sees only the two initial gate activations. Train on the stationary visual prediction problem, 1000 batches of 12 x 32. During development render both possible extra pairs to compute exact expected squared prediction loss over discrete choices, propagating first and second moments of the visual state. This is paired simulation, not online learning or a physical cost saving during training. No action labels, contact targets or gate labels. Deployment uses argmax before acquiring one extra pair, total six looks vs eight. Compare same budget random, always immediate, always prospective, shuffled decisions, and all-visible reference on fresh bank 39300, uninterrupted full-conflict 192 reaches per life. Equal seed/gear mean, all attempts. In every body late B and return require >=.03 hidden gain over random and shuffled, visible loss <=.03 vs original. Require overall (visible + hidden weighted by counts) gain >=.01 vs both constant choices in every body pooled across the two windows. Verify identical selection rates for shuffled control. Do not claim voluntary stopping or self-generated goals.

## Selected observations only · Astra
Freeze the prior two and four exposure gates; this restriction concerns new selector training, not ancestors. Same two inputs, 162 weights, 1000 batches x 12 x 32 stationary predictive sequences. Draw a categorical action from the learner before rendering one extra pair. Estimate how much the executed observation changed future squared visual error by comparing against omitting only that extra pair, holding later observations fixed. No render or target for the unchosen channel. Regress executed output only; no policy gradient. Use the exact backward quadratic of the affine recurrence. Test greedy on 39300 with identical controls. Retain all sensory budget gates. Additionally require pooled combined contact within .01 of the two-alternative trained selector per body. No claim of self-chosen stopping or independent confirmation.

## Optional acquisition · Astra
Freeze selected-only checkpoints. Their two outputs predict the increase in visual error after dropping a sample. The alternative of no extra observation has exactly zero effect relative to itself. Include it in argmax without a price, threshold search or training. Only requested samples reach rendering and Strip. Fresh bank 39400, uninterrupted full conflict, lanes always selected / optional / random permutation of skip mask retaining own channel / never / permuted whole decision / all-visible. Primary late B and return per body, all starts. Require >=.20 fewer extra pairs over the full stream, <=.01 combined loss versus always and >=.01 combined gain versus matched random skipping on every body (pool both windows). Also require <=.03 hidden loss versus always and <=.03 visible loss versus all-visible in each window. Check exact counts including ties, no exclusion. Report total subsystem sample change, not speedup. A lack of harmful predicted samples may legitimately yield no stopping.

Optional acquisition failed. Zero skips in all cells, so no savings and no comparison with selective skipping. Both alternatives can be beneficial when observation has no opportunity cost.

## One pair shared across consecutive reaches · Astra
Same frozen selector and bank 39400. One extra pair available per nonoverlapping two-reach interval. At the first reach compare predicted current gain with predicted next maximum from the current two gate activations. Learn that forecast on previous stationary development streams only. A spent pair is unavailable at the second reach. An unused pair is offered at the second reach against zero as before. This enforces a physical budget, not voluntary stopping. Controls: always, learned reservation, random time with own channel, never, and permuted reservation with own channel. Require 50% fewer extra pairs, <=.01 pooled combined loss vs always, >=.01 combined gain vs random, plus previous visible and hidden requirements. No claim of speedup. No peeking at the next observation.

## Contact through the visual state · Astra
Bank 39500. Continue two identical copies of the four-look timing gates for 1000 batches of 12 x 32. Shared random three-command trajectories in the rigid development family. Keep positions continuous, basis response starts at rest each reach. Gradients through frozen remapping after every command and, for the contact arm, the frozen last motor head on the executed history. Compare predicting actual terminal overlap vs predicting a fresh goal view at reach start. No gate targets, alternative outcomes, desired commands or gradients through physics. Frozen original timing, contact, visual, forced timing, contact wrong content, all-visible in six independent full-conflict lanes. Require contact hidden gain >=.03 over both learned visual comparators, >=.10 over wrong content, within .05 of forced and visible loss <=.03 vs original all-visible in late B and return for every body. Compare executed prediction scores on held development examples separately from physical transfer. No retuning.

## Joint motion learning — Astra
Repeat bank 39500 as paired development data (not independent confirmation). Same seed, inputs and training as contact_timing, enable gradients in Remap too. Compare prior, joint, gates-only contact, forced timing with original remap, joint wrong content, always visible. Retain all four previous criteria against these lanes, all six windows. Check unchanged controls exactly. If unsuccessful do not tune. Check for improvements in contact BCE despite visual drift.

### Frozen crossover
Bank 39500, original controls in 0,3,5. Lane 1 joint gates + original motion, 2 gates-only gates + joint motion, 4 full joint. Attribute degradation to motion in this experiment only if swapping it in loses >=.08 and reverting it restores hidden rate within .03 of gates-only in each window. Require exact replication of joint lane. No training.

### Composed travel — Astra
Bank 39500 development, same joint training, add one consistency loss. From both current sensory strips apply three measured travels successively, match the frozen initial remapper applied once to total travel (mean squared feature error plus contact BCE, no tuning). Teacher only during training. Compare held composition error against unprotected joint and original. Keep prior adoption criteria vs original and gates-only, forced, wrong and visible. Report recovery separately if hidden reaches within .03 of gates-only or better in every window and visible loss <=.03. No adoption for recovery alone. Scalar additive motion is a test condition.

### Self-selected experience — Astra
Bank 39500 paired development. Start from gates-only contact, adapt a separate final remap weight per life, no sharing across lives. Use actual final command logit before receiving terminal overlap. Adam defaults every 12 reaches through carried motion, detach at boundaries, no replay. Lanes prior, online, frozen contact, forced, online with permuted contact labels within lane as negative control, visible. Require online hidden >= frozen + .03, >= permuted + .03, within .05 of forced, visible within .03 of all-visible in each late B and return window. Verify pre-update equality and unchanged controls. No tuning.

### Motion-relative plasticity — Astra
Unrestricted online adaptation missed all six windows. Same protocol and criteria. Only change: plastic branch receives feature difference between measured displacement and zero displacement at the same state. Thus no added update at rest; frozen path unchanged. Report retention within .03 of frozen and visible separately. Do not infer learning from retention.

### Learning a per-life motion update — Astra
Paired bank 39500. Learn a 17-output correction slope on signed motion, updated after each reach by a small network predicting retention and signed innovation from motor input, executed commands, travel, predicted and actual overlap. No target slopes. Train only this network by future terminal BCE through 12 reaches, same 1000 rigid batches. Check held BCE vs zero and shuffled outcome in both seeds. Require same online behavior criteria, retention separately, unchanged controls and first two reaches (first update after all three moves). No tuning.

### Unannounced polarity of the visual motion input — Astra
At identical reading +.5 opposite travels separate an initially centered landmark into -.5 and +.5. Blind exact side ceiling .5 under fair signs, paired sights distinguish. Scope: remapper only, motor retains normal proprioception, learner cannot see motor stream. Train a scalar plastic input weight from before/after views of an independent background patch and signed sensor. Optimize future visual error through 12 random movements, 1000 x 32, fair fixed sensor polarity per life. No polarity or location targets. Test 39800, per-life balanced polarity switches at 64 and back at 128, no reset signal. Lanes calibrated gates-only, learned, raw, reset before every move, shuffled after image, visible. Require hidden calibrated minus raw >=.10 for readable test; learned within .05 of calibrated and >=.05 above each negative control, visible within .03 of visible lane in late B and return for three bodies. Report weight sign before each movement. No tuning.

### Travel gain transfer — Astra
Bank 39900. Train the same visual update with sensor magnitudes 1/2, 1, 2 sampled independently per life. Test balanced unseen 5/8 and 8/5, swapped at each polarity reversal. Replace redundant reset lane with frozen sign-only training (same sensory pairs when trajectories coincide). Other lanes as before. Keep polarity behavior criteria (excluding lane 3 from negative controls). Additionally require lower mean absolute effective gain error than sign-only and >=.03 hidden advantage over sign-only in each window for gain transfer. Report errors before movement. No tuning.

### Accumulating evidence for travel gain — Astra
Gain transfer missed all six. Same data, optimizer, loss and evaluation bank. Replace the single-state rule with recurrent evidence features. Learn a scalar visual difference projection and retain exponentially averaged cross-products with measured travel and travel energy, learned retention, use least squares slope. Fixed form assumes a scalar linear sensor. Require previous criteria plus .03 hidden over first gain training in every window. No tuning.

### Learned combinations of sensory changes — Astra
Bank 39900. Replace prescribed slope with 16 learned products of projections of concatenated visual change and sensor, learned retention per channel, normalized state and a learned linear readout. No explicit gain labels, division by motion energy or selected cross terms. Same training and all previous criteria. Require hidden noninferiority within .03 of evidence additionally in every window. Report exact control agreement and paired differences. No tuning.

### Two mixed channels — Astra
Bank 40000. Rotate actual travel and independent nuisance travel by hidden angle per life. Training angles multiples of 45 degrees, testing halfway between, offset by 90 degrees at 64 then return at 128. Sensor alone does not identify travel (opposite orientations and negated sources yield same readings). Same 16 learned products, two input and two output coefficients. Training 1000 x 12 x 32 frozen visual reconstruction only. Lanes calibrated, learned, first channel, second channel, shuffled after-image, visible. Require calibrated >= best single +.10, learned within .05 of calibrated, >=.05 over both singles and shuffled, visible within .03, mean pre-move coefficient cosine >=.90 in every late B and return. Report transfer apart from calibrated gap. No tuning.

### Frozen transfer to coupled physical sensors — Astra
Bank 40000 spring and slide. Freeze the two-channel checkpoint. Replace true travel + nuisance with rotated individual MuJoCo joint increments (one driven, one passive). Visual travel is still total. Reference coefficients rotate [1,1] for scoring only. Retain all mixture criteria including .90 direction and .05 calibrated gap. Require exact agreement of calibrated and visible controls with previous panels. Report learned-lane joint moments and squared error to distinguish direction from magnitude. No tuning.

### Variable visual contribution — Astra
Same training inputs and initialization. Only change the rendered travel in development: second source contributes a random coefficient uniform on [-2,2] per sequence. No coupled trajectories in development. Paired bank 40000, same gates plus .03 hidden over frozen first model each window. Require original independent-noise retention within .03 before adoption. No tuning.

### Sequential transfer — Astra
From each mixture checkpoint continue +1000 with fresh Adam and fresh matched random streams (402000+seed, coefficient RNG 403000+seed). Treatment varies second contribution as in varmix; time control continues independent noise. No replay. Bank 40000 paired development. Keep all previous criteria. Separately test acquisition: hidden +.03 over BOTH initial and time control in every coupled window. Retention: same treatment weights on original task >= initial minus .03 in each of six windows. Report time-control retention too. No post-selection.

### Repeated distribution shifts — Astra
Bank 40000. Continue continued_varmix without replay. Fresh Adam once then uninterrupted across three blocks of 1000 batches each, same visual reconstruction and variable contribution. Second source successively half amplitude, positively correlated with first, negatively correlated with first (sum/difference divided by sqrt(2)). Per seed at each boundary audit held reconstruction on all three distributions plus independent varied, same evaluation draws; require <=1.10 times entry loss on old and previously trained blocks. On MuJoCo test all four snapshots in parallel with same patch randomness, lanes entry, 1, 2, 3, calibrated, visible. Require every step within .03 of entry hidden on previous joint and independent tasks, visible within .03 of visible and final joint +.03 over entry in each window for progress. Retain .90 cosine and .05 calibrated gap as separate full gates. Check entry, calibrated and visible exactly. No tuning.

### Order and consolidation — Astra
Repeat half/positive/negative and reverse block order with identical within-block CUDA RNG states, verifying forward endpoints against shift checkpoints. One fresh Adam per order, never reset within. Evaluate both final weights and online arithmetic average of every post-update weight (no images stored). Bank 40000, lanes forward raw, reverse raw, forward mean, reverse mean, calibrated and visible. Test raw order sensitivity (>=.03 absolute hidden gap in any window); require each mean pair gap <=.03 plus worst mean within .03 of best prior shift checkpoint on each window and visible loss <=.03. Retain existing progress and full gates. No tuning. One additional parameter copy for averaging.

### Predictive consolidation — Astra
Matched orders, same slow trajectories and bank 40000. Each post-update scalar receives positive mass from one shared linear log-mass model of normalized distance to running mean, current gradient magnitude, and signed alignment. Learn from the next batch via first-order loss change at raw parameters (proxy, not exact gradient at consolidated model). No evaluation data or block labels. Online weighted mean with no stored examples. Compare raw and learned endpoints. Require previous order, peak, progress and calibration gates; additionally worse-order hidden >= prior arithmetic worse-order +.01 for advantage per window. Report negative results. No tuning.

### Three-motion sensory prediction — Astra
Bank 40000 paired forward/reverse. Same streams, slow initialization, 3000 steps, no weight averaging in candidate. Replace one-step backward reconstruction by three successive backward remaps of a separately rendered endpoint of the same first patch after each three-command group. Same observation pairs for online state. Supervision only at four endpoints per 12 movements, extra rendering during training. Evaluate raw one-step vs three-step for both orders. Require worse-order hidden gain >=.03 over raw in each joint window, old within .03 of raw, and prior order, peak, visible, progress and calibration criteria. No tuning.

### Motor score consistency — Astra
Bank 40000, both orders, same batch streams and every one-step reconstruction. Add mean KL from frozen first-command scores on the observed start patch to scores on its reconstruction for both signs of rigid RMS travel response, softmax over nine commands. No optimal action labels or contact feedback. Training only. Check held top-choice disagreement on fresh intermediate angles in both seeds and orders. Require previous three-motion gates against one-step raw: worse order +.03 joint, old >= -.03, peak/order, visible, progress and calibration unchanged. No tuning.

### Prefix geometry (Astra)
Test whether normalizing the learned visual cross signal by past sensor geometry helps. Predict a scalar from each pair of frozen features, fit the two sensor coefficients using strictly previous pairs (fixed-size sums, ridge equal to mean eigenvalue divided by history length, numerical floor), train only through next visual reconstruction. No displacement labels. Compare to both frozen order controls and true displacement substituted only in past pairs as diagnostic. Fresh 408000+seed held batches, 4 distributions, 32 batches each. Require at least 3 percentage points less first-command disagreement than both controls averaged over all frames per seed and no distribution regression over 3 points. No promotion without physics.

### Prefix physics — Astra
Use f32ae02 estimator unchanged throughout all 576 steps including unannounced changes. Reverse the last three training blocks with identical random draws per stage after same stage zero. Repeat motor consistency physics panel and gates, raw forward/reverse controls and prefix forward/reverse. Demand joint gain >= .03 in all four cells and old noninferiority within .03 in six, plus prior retention and calibration gates for promotion. Expect lifetime accumulation to lag after sensor changes. Candidate has extra parameters and different pretraining, a functional comparison only.

### Learned retention in prefix geometry — Astra
Single change from a12791f, learn a shared decay logit initialized at zero by the same 12-step reconstruction loss with identical stage RNG, four models. No change labels, resets or travel supervision. This tests a learned time scale, not event-conditioned plasticity. Require all prior prefix physics gates unchanged against raw and historical panels. Compare directly to cumulative prefix. Log per-lane sums for gain and relative travel RMSE over the two scored windows. Expect improved recovery but possible loss in weak sensor directions.

### Estimated motor history — Astra
Freeze 556f1bd models. Fresh bank 461000, paired privileged and estimated runs, otherwise identical flags. Feed the pre-update estimate to all four experimental motor histories for all three moves, including downstream learning. World physics, generation of visual pairs, contact scoring and two reference lanes retain simulator access. Compare worst-order hidden contact with privileged retained within .03 and with equally deprived raw by +.03 joint or -.03 old. Also require order gap <= .03, visible within .03 of visible reference, direction >= .90 and hidden within .05 of calibrated. Require all ten cells. Verify paired reference counts. No physical camera claims.

### Roadmap 1 — mechanics only, Astra
Bank 462000. Estimated history only, independent disturbance channel with fixed mixing. Keep stimulus sign and actuator law stable. Rotor to spring or slide and back, plus rotor sham. At each swap restart hardware at rest, translate targets with tip so relative offset is preserved. Do not reset learned state. Count every hidden start. Compare minimum over retained orders at 32:64, 96:128 and first return reach 128 against .80 and initial-to-return loss <= .05. Report first middle and late return too. This is a two-seed feasibility test with within-reach evidence, not the six-initialization frozen bidirectional adoption test. Check reachability and sham before interpreting.

### Stage 2 — information in a real movement, Astra
Two-command Rotor screen. Same two gears, frozen seq_varied eye. From rest, motor polarity independent of target. Prior command zero or +/- .13 and resulting displacement from a separate three-tick encounter with the same polarity. Reset mechanics before test. No known flag. Choose - .13, zero or + .13 for three ticks then -.26, zero or +.26 for eleven. Target magnitude uniform within .19 of final pulse range clipped to 1, random side. 10001-point preflight: idle with known polarity can hit 100%, idle without it at most 50%, random nonzero then informed .798/.712. Always moving can also work with a known polarity by choosing direction. Test actual selectivity separately.
Train two contact predictors from factual terminal overlap. First compares outcomes after the learned second choice. No probe label or bonus. Seeds 1/2, 4096 paired starts per gear, held lighting. Require unknown contact >=.65, known >=.90, movement unknown minus known >=.20, unknown advantage >=.10 vs idle and >=.10 vs flipping just first feedback, known loss under flipped feedback <=.05. Compare passive random pulse, masked and paired reversal. Require all four cells. This is a new head screen with prior evidence supplied, not a continuous-life pass.

### Paired evidence follow-up — Astra
The command-only held intervention collapsed to zero movement. Remove all missingness cues. Two prior encounters always have nonzero commands and motion. Both have independent 1/8 probability of reversed drive. Their agreement yields high confidence, disagreement leaves fair polarity. No reliability flag, hand comparison or agreement label to the heads. One raw extra command/response pair, same optimizer, steps and physical screen. Pair evaluation by reversing only second prior response. Sample sign conditional on agreement (49:1), fair on conflict. Reuse f6fd472 gates across all four cells, require performance on held illumination and report passive and feedback forks. Fresh seeds 465000/466000 offsets. Still a separate probe, no claim of retention.

### One structural retry — Astra
6d62244 raw concatenation failed 0/4. Apply one shared learned quadratic projection to every past command/response pair and average before each head. No cross-episode labels or hand-selected features. Same 465000 training streams, budget, 466000 evaluation. Require the existing gates plus at least .20 increase in movement for prior_flip vs agreement in every cell. Fresh 467000 confirmation only on pass. Additional parameters disclosed. Stop this branch on miss.

### Late target and finite impulse — Astra
Previous always-move loophole. A hard impulse budget of 11*.26 alone still lets an informed first pulse aim toward a known goal. Delay the initial stationary camera image until after the first command. Left/right equiprobable and hidden at choice. With two independent 1/8 polarity errors, agreement gives 49:1 odds, conflict fair. 10001-point preflight on the same target support shows idle ceilings .98/.50 and forced movement ceilings .79337/.71228 for either history on gears 0/1. Physical budget debits absolute first impulse from the second. No reward shaping. Same Pool heads, first gets no image, same training schedule. Training seeds 468000+1,2; held lighting bank 469000 and locked confirmation 470000 on pass. Require previous 6d62244 and 4e78999 gates plus >=.08 mean contact advantage vs permuting first commands over balanced conflict/agreement within gear, each seed and gear. Score every start. No claims of sustained development or autonomy without continuous transfer.

### Uninterrupted transfer — Astra
Freeze late heads. 471000+2*seed+gear. Each of 256 parallel rotors carries state through 192 reaches, independent fair initial polarity, iid 1/8 flip before each subsequent reach. Supply last two actual final motor commands and their first three ticks of displacement, both expressed in .26 units, initially zero. No sign, change or goal available for first choice. Matched control randomly permutes own lane first actions across lives at each tick, then uses its own history for the terminal command. Idle and feedback-masked controls. Every start counts. Require in each cell +.03 overall contact vs matched and idle, +.10 contact vs masked on first reach after an isolated change (current sign same as previous, previous different from two back), and .20 higher movement there than after three equal polarities. Report immediate change separately. Viewer replays a sampled own reach. Fixed two-step input window and simulated movement remain scaffolding.

### Carrying velocity, Astra
Braking control restored >.85 overall. Keep the late first predictor fixed. Expose the second to all three displacement increments instead of their sum and train on random initial drift or rest, same paired history generator and 2000 updates. No true velocity input. This combined transfer attempt changes training support and input, not a component ablation. 472000+seed training, repeat 471000 stream gates, additional requirement >=.80 overall and no more than .03 loss in rested paired contact. Stop on miss. 

### First choice with ongoing movement — Astra
The blind expected upper bound is .865/.922 assuming known sign. Freeze the late first and trace second heads. Learn additive score changes proportional to the last measured angular increment, with coefficients from each head input and that increment. No speed label or action target. Rest equality by construction. Use random continuous rotor streams with factual contact targets, learned second responses during first-head development. Seeds 473000+seed. Fresh 474000 stream, same four lanes and gates as c16d471 plus >=.80 overall. Report original criterion even if the switch-associated movement contrast fails. Independently ablate latest increment to measure contribution. No promotion without rested identity.

### Ongoing paired causal audit — Astra
Post hoc, freeze 43ba151 candidates. At identical first command, history, image and actual rotor state, evaluate second command after masking the three motion increments and after replacing them with the increments that the opposite drive would produce. Score both in the unchanged factual world. Report paired drops, split immediate switches vs stable. Also measure cancellation of passive terminal drift by the first pulse. Never feed the counterfactual to a factual stream. These are use tests, not evidence of an intention to explore.

### Hidden volatility, Astra
Same rotor and delayed sight. Each life starts in a fair hidden regime. Regime changes independently with probability 1/32 per reach. Polarity flips with probability 0 in stable, .5 in volatile. No switch, time, uncertainty or sign input. No manual resets. To isolate information from braking, include 14 zero-force physics ticks between reaches, preserving time, speed and position. Residual speed fraction .00303. Blind pulse ceilings .793/.712 vs idle 1/.5 given previous polarity in the two regimes. Also evaluate zero-gap transfer separately. This changes the world, not the 80% ongoing gate.
Frozen seq_varied eye, standard GRU16 and two factual contact predictors replacing explicit two-pair history. Random development commands; first head learns outcomes after learned terminal choice. 2 x 2000 batches, 32 reaches x 32 lives each, seeds 475001/2. No replay. Screen 476000+2*seed+gear, 256 lives x192, held lighting. Within each cell require >=.20 volatile minus stable first movement, >=.03 overall gain over same pulses permuted across lives, >=.10 volatile gain over idle and over hiding first feedback on same state, stable >=.90. All starts, no burn-in. If pass, confirm shifted hazards .02/.48, switch probability 1/48 bank 477000. Report no-gap separately. No replacement of previous controller.

### Ongoing correction on hidden regimes — Astra
Freeze 530057f, add only last-tick scaled score branches as in 43ba151. Train corrections with 478000+seed streams without passive gaps. Run all three previous banks with the same conditions, thresholds and control lanes. Require all continuous cells, <=.03 overall regression on both paused panels. Confirm on unused banks only after success. No weight or hazard adjustment on failure.

### Memory intervention — diagnostic only
Frozen 530057f controller. Same random command streams with 16 earlier consistent vs independent drive signs, then one, two, four or eight identical observation vectors with one stable polarity. Match previous command stream and recent measurements exactly, swap prefix assignments by pairing, with no policy feedback. Compare propensity for nonzero blind first action. Positive gap after two matched observations on all four seed/gear cells supports use of a longer history. No new controller or selection by this result.
### Interleaved surfaces — Astra preflight
Two interchangeable manipulanda on one rotor. Independent random 16-dimensional unit surface signals per life. First contact gives the signal before delayed sight, never target or sign. Independent fair object draw. One actuator stable and the other fair at each encounter, assignment randomized per life. Queries before movement cannot use current outcome. With balanced sides and occupations, an object-blind first policy has equal expected movement rates across roles (current identity independent of all past; in a given life it can still bias prior estimates). An informed observer can idle on stable after learning its sign and pulse on volatile. Test all starts. Preserve ordinary 14 passive ticks, no reset. Verify numerical identity on a single surface before testing contacts.
Preflight passed 192-step constant direction identity at double precision. Frozen 0c9b4ae base. Replace h by H, read e^T H, add e times the GRU change, fixed-size 256 vs 16 values. This is a designed directional recurrence, not learned binding or proof of WEAVE novelty. No object index in model. Bank 480000+2*seed+gear, 256 lives x192. Compare original shared vector, independent surface permutation per step, same first commands shuffled, masked first feedback. Require each cell >=.20 volatile-stable movement difference, >=.03 overall contact over each of the three live controls, stable >=.90, volatile >=.10 above paired mask. Score all starts. Re-use weights without retraining, confirm with 481000 swapped roles at step 96 and 482000 cosine .8 separately. Report halves for swaps. Do not call object routing a learned concept.
### Sensor repeatability check — Astra
Break exact repeated directions. Four new 4x4 unit textures per life, two stable, two volatile, assignment random, no labels. Each encounter adds independent Gaussian readout variation (per component .1, i.e. .4 RMS vector norm), random gain [.5,1.5], sensor normalizes. Shuffle control receives the same observation distribution from independently drawn surfaces with matched sensor noise. Reapply 88f6822 decision unchanged, bank 483000. Extra negative control 484000 identical textures across all four under the same noise, expect no movement separation. These are synthetic textures. No learned invariance claim.

### Learn which surface variation persists — Astra
Stage 2/3 bridge, frozen 0c9b4ae plus 88f6822 recurrence. Synthetic continuous 16-vector: 4 persistent dimensions, 12 new every encounter, equal energy per dimension before fixed random orthogonal mixing. Preflight raw same mechanism dot ~.25, other ~0. Correct QR signs to prevent hemisphere bias. Each life draws random orthogonal mechanisms, signs and roles. Train on two, test on four. A bias-free normalized linear map starts at identity. Fit only it and an auxiliary linear readout of the frozen GRU state predicting first displacement given command, never identity, similarity, role, contact, or correct action. Auxiliary discarded before physical test. 2000 random 16-step batches of 128, 485000+seed. Surface geometry check on fresh appearances before action runs. All starts. Same gates as 88f6822 against raw directional, independent cue association and matched count. Bank 486000 orthogonal, 487000 independent unit directions, 488000 new sensor mixing as a stress test. Report failures. Keep the 14 passive ticks and same simulated delayed sight. This tests learned invariance to a fixed nuisance subspace, not arbitrary concept induction.

### Contingency control — Astra
Post hoc falsification. Keep exact 485000 training streams but rotate the sequence of cue indices one position in time within each life, breaking their alignment with outcomes without changing cue counts, persistent subspace or per-step noise. Compare geometry at 489000. If mean same-core cosine remains >=.90 in both seeds, retract dependence on temporal contingency. Also report independent matched-control contact on orthogonal panel.

### Equally recurring decoy — Astra
Because shifted cues still pass, give two independent 4D factors with identical recurrence, same unit norm, same random orthogonal distribution (raw expected same-factor cosine .25 for each, difference zero), 8 fresh dimensions at sqrt(2) norm. Orthogonally mix all 16. Hold every input identical and exchange which factor governs the motor law in twin development runs. Both models see only movement outcomes, never labels. 490000+seed, same budget. Held 491000 four-way test: two factors drawn independently, test a common sensory and action world governed by factor 0. Require each encoder's relevant-minus-irrelevant cosine >=.50 with signs exchanged and the factor-0 model to beat its twin by .05 contact plus 88f6822 gates. Stop on failure. This tests predictive feature learning only.

### A-B-A within-life feature selection — Astra
Frozen factor0 and factor1 surface maps and volatility core. Fixed-factor preflight stable contact gap .148–.211, selectivity .795–.872. First choice at an unannounced switch is unidentifiable. Learn a shared small recurrent modulator from random movements, using one state per learned projection (no tool index). It reads each candidate state and resulting sensory trace, predicts relative read strength and write fraction. Fit only motion prediction, never role or switch. Compare equal read/full writing, either single map and learned read with full writing. No explicit change trigger. Two encoder prior is supplied, not invented in life.
Development 493000+seed, 1000 batches of 64 steps, random switch and first mapping. Physics 494000+2*seed+gear with paired opposite initial assignments, 256 lives, four values per feature, 192 reaches, hidden changes at 64/128, 14 passive ticks. Score all starts. Require final 24 B and return hits >=.80, each >=.03 over equal, return within .03 of initial final 24, active projection mean weight >=.75 each late window. Separately require end-B old stable direction readout >=.80, within .05 of end-A and .10 above forced full write. Use frozen terminal head on reserved positive target, no pulse, evaluator only. Report first return 8. No claims of adoption on a subset.

### Return exposure only · Astra
Same 493000 training, randomly circularly shift the single switch per life with an independent RNG so both law counts, surface sequence, controls and fixed signs remain matched. Shifts can leave one switch. No boundary inputs. Same 494000 paired test, original gates and all eight cells, compare 1ca9bd7. Stop exposure-only if any cell fails. Check fixed lanes identical.

### Relative write allocation · Astra
Independent sigmoid writes saturate near one. Replace only the write sigmoid with softmax across projections after feedback. Same random circular shift training, tensor counts, initial parameters, held physics, registration 00045c9 gates, all eight cells. This imposes competition, does not specify the winner. Compare against recurring, check fixed controls. Reject on any failure. Also measure absolute write difference on 496000 diagnostics.

### Fixed half diagnostic · Astra
After seeing first competitive seed (old probe .795–.865), hold trained competitive parameters constant. Replace only learned writes by 0.5 for both candidates, same total update fractions. Compare pre-return probe, first eight return and late B on matched worlds. Require .10 pre-return advantage in every cell to credit allocation for preservation. This is a post-training ablation, not independent training or a new adoption gate.

### Command-motion interaction · Astra
Compare 420e9df competitive to identical architecture, parameters and development stream replacing the modulator's raw candidate h with h times the inner product of normalized commands and corresponding observed displacements (sum first three increments and second measurement). Allows every linear projection of h to interact with evidence. No law or reliability labels, no specified update direction. Includes inertial contamination. Same eight cells and all 00045c9 gates, reject on any failure. Fixed lanes must match. Also measure actual deployed write fractions by active projection, evaluator only.

### Same-history selection intervention · Astra
Competitive 420e9df, identical worlds and orders. Fork the learned lane before each movement and force the governing or opposite projection for both commands. Measure hit, change of first command and compare to unmodified movement. Also mask the intermediate motion trace at the terminal head in separate forks to estimate dependence on feedback. No intervention reaches next history. Require exact replication of all base counts. Prioritize read selection alone only if forced governing gains >=.03 over natural and beats opposite in every cell on both late B and late return, all starts. Report first 8 return separately. Privileged evaluation only, no adoption.

### Shared responsibility · Astra
Tie current write allocation to the next read distribution after movement. Primary comparison against competitive, replication on interaction inputs against interaction. Only change per pair is tying. Keep unused second output for matching RNG. Same streams, all 00045c9 gates in each cell, no pooling to pass. Check identical fixed-control hits and exact alignment of writes with next reads accounting for label reversal. Report immediate return. Stop tying alone on failure.
 
### Own first movement / Astra
Shared competitive against 373017d. Replace only uniform first commands during development with frozen first head acting on current mixed recall. Keep random second movement, first-displacement loss, same worlds, motion matrix and passive decay. Matched control executes a within-batch random permutation of own lane first commands at each reach (same histogram, independent RNG). Both update from their own resulting movement. No gradients through choice. Confirm sequential dynamics match vectorized replay. Same archived physics and 00045c9 gates. Require all eight plus .03 own over permutation late B and return to credit self selection. Track nonzero command fraction as zero commands give no direct prediction gradient.

### Local forecast disagreement / Astra
Single bottleneck: how does a shared gate distinguish two memories? Compare shared_competitive (373017d) with its same development, random movements, parameter initialization, optimizer and loss. Replace the gate input h by the squared residual of the candidate-specific first displacement forecast using the existing linear training head (broadcast over 16 channels to preserve dimensions). Keep observed trace and command, and retain this 17-parameter head at deployment. The direction and duration of the effect are learned. Negative control uses randomly exchanged residual assignment per life and step, separate RNG at training and evaluation. Original eight-cell gates 00045c9, also require .03 gain over scrambled late B and return each. No adoption on subset. Related theoretical precedents https://doi.org/10.1038/s41586-021-04129-3 and https://doi.org/10.1016/S0893-6080(98)00066-5 . No claim of human innateness or novelty.

### Write credit ablation / Astra
Freeze only the gradient from state writes into their fractional allocation, retaining exact forward equations. Compare raw shared against shared_competitive and local residual against local_error. Same initialization, development and evaluation. Support gradient interference only if each late B and return active share increases by .10 in each paired cell. Adoption separately requires all 00045c9 criteria. Close stop-gradient on miss.

### Risk before averaging / Astra
Compare local_error and shared_competitive to the same variants trained on the weighted mean of individual squared forecast errors instead of squared mixture error. Original gradients through writes. Difference is exactly the weighted forecast variance, no hyperparameter. This can also favor overconfidence. Keep development, parameters, RNG, evaluation and 00045c9 gates unchanged. Require active shares >=.75 in each late window to credit selection alone. No joint adoption on a subset.

### Motor copy intervention / Astra
Frozen risk_shared_competitive. New 501000+seed synthetic bank 512 lives, matched A-B-A timing, own first command and random second as in own_first. Branch the gate context only: identical candidate recalls, observations and actual trajectories, independently permute paired command copies across lives at each reach, or permute entire command-motion tuples. Measure governing share in final 24 each phase. Require intact share >=.75 and .10 above both controls in B and return for both seeds for evidence of use of action-linked feedback. Probe only, no test of consciousness. Include A-A-A twin with same randomness to separate duration from change.

### Prospective self-change / Astra
Parent risk_shared_competitive. Before allocating an update, re-read each current cue under the already calculated full proposal. Feed squared change of the shared learned motor forecast (unit command response) through a zero-initialized 16-vector into the gate input, retaining raw h. Stop gradient only on the measurement so the predictor cannot optimize its own report through the gate. No extra experience. Match architecture with random exchanges of the two measurements per life and step, independent RNG. Original paired 494000 worlds and all 00045c9 criteria. To credit the loop require late A share +.10 vs both parent and exchange in every cell, late B and return hits no worse than parent by >.01, and within-checkpoint removal reducing late A share by .05. No claims of agency or novelty. Stop this sensor on failure.

### Temporal self-evidence preflight / Astra
Frozen prospective on 504000+seed, first 64 reaches of motor_copy with own first, no switches. Evaluator only. Compare lower cumulative squared forecast error vs smaller proposed forecast drift and single latest error at reach 64, half credit ties. Require cumulative error identifies governing projection >=.75 in each seed and beats latest by .10. Break attribution by independent exchange at each reach, require .45-.55. If missed, reject this evidence as sufficient. No new memory in agent.

### Recurrent evidence readout / Astra
Use risk_shared_competitive training with its raw recurrent context. Replace final scalar read/write logit by a learned recurrent logit. Its innovation is a learned linear combination of the original output and squared error of its own first motion forecast. Its retention is sigmoid of the second context output, initialized as in parent. Compare with the same innovation and no retained logit. No sign, window or change indicator provided. Immediate and recurrent variants train from scratch on matched streams. Pass selection only if each late window in each cell >=.75 and late A improves .10 over immediate. All 00045c9 requirements for adoption. Close if missed. No claim that this architecture is innate.

### Same denominator / Astra
Reproduce 77d1f1f. At end of reach 64 compare cumulative classification and post-observation natural gate argmax (ties half), mean share. Also report before reach 64 using only past evidence and changes of actual first command under switching to retrospective lower error projection on that reach, no intervention into history. A gap >.10 in both seeds warrants targeting selection. No claim of reach improvement.

### Relative reliability / Astra
Risk_local_error gate sees absolute squared errors plus motion. Common errors can reflect motor scale and uninformative movements. Replace absolute error by signed difference to the other candidate, same broadcast, same motion inputs, same predictor, gradients and random streams. Matched negative control exchanges credit per step (498000+seed, evaluation 499000). No imposed winner or persistence. Require original gates 00045c9 all eight and .10 late A share above swapped each for attribution. Compare risk_shared_competitive too and report first eight return. Stop relative input alone on miss.

### Uncertain recurrence / Astra
Against risk_shared_competitive vary only whether any switch occurs. A fair draw per life on an independent RNG leaves the existing cyclic schedule intact or keeps its first law. No switch labels or timing inputs. Same 64x64x1000 budget, maps, random movements, optimizer. Require all original gates in all eight cells. Selection milestone only if each late A/B/return share clears .75. Report first eight return and stationary first segment. Stop this distribution on failure.

### Continuity without extra observations / Astra
Test whether shared risk learned to select before and after a change with the same weights. Matched 333 streams of 64 lives x 192, 999 updates, 64-step truncated gradients. Random initial assignment, two switches at independently sampled reaches [32,96) and [96,160). Development 507000+seed. No boundary inputs. Carry both context and state detached across optimizer steps vs clearing both at steps 64 and 128 on the very same sensor stream. No mechanical reset. Same 00045c9 gates in every cell, separate selection criterion all three late shares >=.75 each. Compare early return and old probe. No credit for continuity without improved worst-window share vs reset in each cell. If selection passes, test untrained switch times and stationary streams before attribution.

### Channel-wise agreement / Astra
Starting from continued, supply a candidate-specific product of pre-update recall and same-cue recall under the full proposal, added to raw recall via a learned zero-initialized 16-vector. Unlike the scalar proposal drift this retains channel identity and gradients through the comparison. Broken attribution control independently exchanges the products between candidates (508000+seed training, 509000 evaluation). Same development, optimizer, worlds. Require +.03 first eight return contact over continued and exchanged each cell, no late B or return decline >.01 vs continued, plus 00045c9. Record first eight B, first reach and first eight shares. Reject on any miss. No hidden law input.

### Self-weighted surprise / Astra
Matched continued development. Expose the gate to prior read allocation and squared candidate first-motion residual, plus their product through zero-initialized trainable vectors. Residual and allocation copies detached. Compare matched control with allocations exchanged randomly per life/step (510000+seed, test 511000), preserving error identity. The head is retained from training. No switch label or action prescription. Require first eight return +.03 over both continued and shuffled, no late B/return regression >.01, all 00045c9 criteria each cell. Also report early B. Close on failure.

### Within-life persistence audit / Astra
Exploratory after observing almost unchanged mean shares in seed 1. Fresh analytical movements (motor_copy protocol, bank 512000+seed, 512 starts, 192 reaches). Count per life whether preferred projection at step 63 differs at 127, both switches tracked (also step 191), and zero sign crossings in steps 40:192. Report mean absolute allocation change 63 to 127. Compare self_weight with its own prior input replaced by .5 on both projections throughout, and continued. Call lock-in only if fewer than .10 switch and clamping lifts switching by .20 in both seeds. No adoption from audit.

### Full movement forecast / Astra
Remove self_weight. Return to continued. Estimate both three-tick displacements from two normalized commands with a candidate-specific learned 2x2 causal linear response (three free coefficients, no later command in early forecast). Equal mean risk of both observations. Pass detached pair of squared errors into the recurrent gate through zero-initialized gains; control hides the second residual only while training the same predictor. Same 507000 exposure. No priority or switch signal. Require 00045c9 and +.03 first eight return over continued and matched control in every cell, late B/return loss <=.01 against continued. Report first eight B, command-zero fraction, and second-residual discrepancy on zero first commands in deployment. Reject on miss.

### Matched gear audit / Astra
Freeze both_moves. The original target magnitudes span .400-.780 and .695-1 respectively, so use their intersection and bank 513000+seed across both gears. Same images including probe, patterns, hidden laws and orders. Within each gear pair unmodified and counterfactual sensory scale lanes. Multiply only motion increments and response passed to recurrent update by the other/current gear ratio. Keep commands, terminal controller, physical movement and scoring untouched. Labelled evaluator intervention, never a candidate. Report early return, late B/return, old probe. Pursue sensory normalization if changing recurrent amplitude closes half the natural early return gap on gear 1 without losing >.01 late returns in each seed/order. If same-target absolute gap <.03 call amplitude attribution inconclusive. No adoption.

### Reachability after gear reversal / Astra
Observed gear 1 ahead on common absolute targets, reversing original ordering. Check from rest whether perfect second-command choice after each possible first movement can hit >.95 of each side of shared targets. Exact uniform interval coverage using measured MuJoCo response and hit radius. This is a diagnostic, no agent changes or adoption.

### Matched recoverability / Astra
Use same banks, signs and target percentiles. Distances per gear where from rest neutral permits either side, first motion toward permits same side, away cannot recover. Check endpoints before running. Gear-specific original probe. Compare early return, late B/return and retained sign. Require absolute mean early gap <.03 in both seeds to call the large gap removed. No adoption. Passive residual velocity can move boundaries.

### Information and actuator ceiling / Astra
After matched recoverability, compute a population ceiling conditional on legal commands, no target before first command, independent uniform side and independent sign on half of objects. Give evaluator knowledge of all stable signs, and exact response sign after nonzero pulse. Use geometric hit intervals and bound initial velocity under 14 passive ticks. Report original and matched-hard separately. An expected ceiling below .80 invalidates using .80 on that distribution only.

### Astra | repeated reversals, before training

Keep both_moves architecture, loss, 999 updates and evaluation. Training only.
Renewal flips independently at each boundary with probability 1/32 (one expected change per shortest initial exposure of the previous schedule). Periodic control has exactly the same count per life, evenly spaced with random phase. Separate shared RNG 514000+seed. Neither timing nor identity is exposed. Expect faster return from learning to reinterpret own movement errors across repeated changes.
Require original 00045c9 joint gates, first eight return +.03 versus both_moves and late B and late return within .01 or better in each of eight paired cells. Report early B separately. Require positive early return differences versus periodic in every cell to attribute benefit to irregular timing. No timing sweep.

### Astra | both movements chosen in development

Before execution. Same both_moves loss, frozen controller and 192-reach training schedule. Let that controller issue both commands using current mixed recall, first displacement and fresh training strip. Pair with cyclic reassignment of whole command pairs between lives each reach, never to self. Same command histogram, different body-command coupling. Same MuJoCo linear response table with passive carry as baseline. No gradient through actions. Verify online and batched dynamics agree first. Expect own commands to improve early return by .03 against both paired and archived both_moves without losing >.01 late B or late return against baseline. Require original joint gates and these differences in every cell. Report first B separately. Reassignment also disrupts current sensory alignment so a win alone cannot prove self-representation.

### Astra | decision timing ceiling

Before inspecting own_pair trajectories. At each of first eight reaches after each switch, fork MuJoCo from the same state. Hold first command fixed, try all possible second commands, separately both frozen candidate reads. Count attainable additional contacts only where first command moved (zero command produces no sign evidence). Compare with alternatives changing first command too. Verify reconstructed endpoints and archived hit counts. If even oracle choice between two reads after moving gains <.03 for any return cell, drop that isolated intervention as a way to meet the all-cell immediate recovery target on fixed histories. Bounds do not apply to future changed histories. No oracle enters learning.

### Astra | first-command calibration

Before execution. Freeze own_pair, including the memory update. Add zero-output residual MLP to existing contact logits. Input mixed recall and both recurrent contexts before the first command. Paired control reassigns only contexts across lives during training. Same sampled first command (uniform as in original volatility training for action coverage), frozen actual second choice, measured contact only for executed pair. No switch labels, alternative targets or replay. 333 x 64 lives of 192 reaches, 999 Adam steps. Expect aligned context improves first eight return by .03 over own_pair and shuffled training, while keeping original joint gates and late B/return within .01 of own_pair in every cell. Fixed control lanes retain original commands. No interpretation as self-directed exploration during training.

### Astra | one decision, later consequences

Evaluation only, own_pair. Fork independently at 64 and 128. Clone natural lane into existing lanes 1-3 at the decision, force -1,0,+1 once, resume self-choice with exact same future stimuli. Verify factual lane and realized-action fork. Compare mean of two pulses minus zero within natural idle and natural moving strata. Expect later contact gain in idle stratum if a single missing pulse delays recovery. Separate immediate, following seven, remainder of phase, old forced read at 128 for first fork. Pursue delayed feedback as a primary lever only if idle next-seven mean gain >=.03 in both switches and positive in each seed, without >.01 forced read loss. This does not license a pulse rule. Evaluate all histories including volatile items.

### Astra | first transfer to withheld combinations

World checked 256 lives: 4x4 attributes, 12 seen equally, one unseen partner per level via random matching, sign balanced per factor. All stable, causal factor alternates A-B-A or B-A-B. Ideal sign 1, constant and last-only .5 over all four disjoint pairs. No timing or label inputs. Frozen own_pair in fresh banks 518000+2*seed+gear. After 64/128/192 self-driven reaches fork four novel pairs from identical history. No probe feeds back. Compare intact, cleared and other-life neural history on identical bodies, test neutral initial pulse sign read on positive target and natural physical contact. Also force original factor read after B on old-law sign. Expect transfer. Require mixed read >=.80, natural hit >=.80 and >=.03 over both controls each phase, original factor read after B >=.90 across each seed, gear and order. Report disagreement subset. This is compositional use of familiar factors, not evidence of discovering feature axes or social learning.

### Astra | sensory mixing boundary

After initial combinations passed, repeat identical banks and gates with wiring(novel=True) only. Expect degradation if success depends on the trained sensory subspaces. No adjustment or updating projections.

### Astra | individual sensory mixing and temporal coherence

Same gates as 2536089, same own_pair, 518000 banks. Each life has independent orthogonal sensory wiring from a separate RNG, shared across paired law orders. Test two views per reach with independent nuisance and unchanged object. Baseline averages the views. Intervention uses that average after projection through running symmetric cross-covariance of earlier paired views (uncentered second moment, Frobenius scale immaterial after normalization). Control pairs second view from another time within the same life by a one-step lag. No outcome, phase, attribute or target information. First step fallback raw average, matched lag control uses first pair intact. Probe never updates statistics. Clear and exchange the sensory statistic alongside state. Expect stronger sign read but risk of losing prior law. Require original gates and >0 mean sign gain over averaging and lag in each seed for adoption. A sensor covariance is an engineered preprocessing hypothesis, not learned concept formation.

### Astra | stable-signal upper diagnostic

After paired_views underperformed averaging, isolate nuisance removal from factor separation. Reuse two_views and suppress only synthetic nuisance in both views before mixing (evaluator-only, inaccessible at deployment). Same gates. Expect residual failure to retain old law. If all pass, investigate sensor stability. If sign or old read still fails, noise removal alone does not suffice for frozen projections. This is not a universal bound.

### Astra | retention read audit before 3D transfer

Replay clean_views exactly. At end A save evaluator-only routing weights. At end B test both single projections, the end-A mixture and current mixture against old signs on identical clean probes. Fit diagnostic ridge on first 128 lives per order and evaluate last 128 (both projections, no life identifiers), separately at A and B. Compare same held cues and sign balance, no writes. Evidence of access limitation if B held-out decoder exceeds forced B by .05, evidence of reduced accessibility if matched decoder falls .05 from A. Neither proves erasure. No model changes.

### Astra | three-object transfer

Audit c6bbf55: forced .7400 to .6528, A routing restored .7463 after B vs .8632 before. Current mixture .5348 against old law. Held-out ridge .9211 to .6772 vs forced .6516 on same B half, below .05 recovery criterion. Evidence for access effects and reduced linear accessibility, not proof of deletion. Close this branch.

World check 54 forks. Three sliders and three free boxes in MuJoCo. Every combination of first and second commands and sides pushes selected box over 1 cm iff final effective direction matches. No early object displacement. Balanced blind final direction .5, perfect 1. Frozen own_pair chooses object by maximum predicted touch across object/action pairs. No surface labels, fixed routing or external reward. Familiar mixed synthetic cues plus projected target strips. Staged table resets between trials, neural history persists. For each seed 16 lives, balanced order, 192 trials, alternating causal factors every 64. Compare no neural history and uniform random object with intact action selection. Expect late 24 success >=.85 each phase and +.05 over cleared, and early eight after switches +.03 over random object in each seed for evidence of immediate selection benefit. No intrinsic exploration claim. Record choices and contact. No model fitting.

### Astra | contact-world entry

Claude b0f6f93 merged. Use frozen own_pair, existing core.first contact predictor and recurrent update. New sensor adapter learns through frozen logits from actual sensed contact during last half of executed motor burst. Uniform sampled command during development, three torque ticks plus five passive ticks for all actions, no conditional stop or object rules. Identical for evaluation. No hidden fields for control. Scratch sensor adapter before training, learned, same learned with neural history cleared each decision. Check locomotor access first on 32 development starts 720000..31 per regime and each network seed. Expect at least one fruit on >=.75 of lives in each cell, >.10 improvement over untrained. Require >.05 improvement over cleared on volatile and stable to credit neural history. Report all deaths and actual food. Existing social/contact gates unchanged. This is contact prediction only, not proof of selective checking. No simulator-derived action targets.

### Astra | contact readout transfer

Entry failed, 0/32 and 13/32 with any fruit, all dead, clearing history unchanged on access. Isolate frozen readout mismatch: same initialization, streams, budget, architecture and gates. Copy core.first and allow only that copy to adapt along with the sensor. Save separately. If clearing history matches access again, do not credit memory. No repeated motor tuning.
### Astra | body prediction across movements

Pre-run. Original motor bursts solve access but not meaning. Test a new transfer arm initialized with the own_pair core GRU only, trainable, with learned movement-conditioned sensory projection and predictions of sensed touch and final whole. Choice maximizes predicted whole only. Symmetric pulse durations 1..16 in either direction and coast for remainder of 32 ticks, same family everywhere. No object selector, if-check, belief labels or target coordinates. Accelerated development uses randomized independent scenes, measured MuJoCo pulse trajectories from rest, random commands, stores and sensory feedback, no death truncation in synthetic training. Expose dark/light cue and body change, no law. Evaluation in unmodified contact_world including gaps, deadlines, death. All 32 starts 720000..31 per seed/regime, compared with erased recurrent state. First meaningful progress requires positive survival both stable and volatile per seed, better volatile good meals per start than erased and better than 50% correct on completed fruits. Report full existing gates separately. No claim of integration if unmet.

### Astra | body-only control

92cc5fb failed volatile (0/32 each). Stable 16/32 both even cleared. The synthetic light cue described the transition INTO the current episode while the recurrent cell consumes feedback AFTER it. Correct the temporal alignment for all new arms. Paired comparison same seed/commands and budget, one with tactile co-prediction and one using only observed whole change. Hypothesis: predicting transient contact along the entire path competes with selecting evidence at its end. Same gates. No final seeds.

### Astra | policy-collected exposure

Body_only stable 30/32 both, volatile 3/32 and 1/32 vs 0/32 erased. Aligned tactile 0/32 volatile. Continue body_only for one original 4000 update block. Frozen pre-block predictor proposes motor actions from current scene and store with neutral context, since sampling scenes in parallel. Current learner gets only outcomes of executed commands. Matched control reassigns proposed command to another life in the same batch. No hidden law, sign or object IDs for proposal. Same streams. Compare true volatile survival and after-bad success including deaths on next round. Require survival gains over both controls per seed and stable within one life of body_only. Report on previously unused 720100..163 too. Full contact_world gates remain unchanged.

### Astra | associative motor evidence

fc213a1 rejected. Fresh volatile survival collected 4,12 vs reassigned 7,7. Stable 47,51 below 55,61. Test one structural change on body_only schedule. Add learned bilinear interaction between projected visual activity and the four motor/body/light inputs before the recurrent cell. Zero initialize for identical start. No prescribed polarity, switch rule, thresholds or object identity. Same 4000 updates, same RGB-free synthetic episodes. Require higher volatile survival than body_only in both seeds on development and replication, stable within one life, and improved fraction of good rounds immediately after a bad meal including deaths. Test effect of removing the interaction after training. Original contact gates still apply.

### Astra | isolate outcome-dependent belief revision

ba07499 trained as interaction, renamed contact_cross due old name conflict. Fresh stable seed 2 loss two vs allowed one, so reject adoption. Test with no further fitting. Volatile 720200..720263. During natural life at first negative fruit with no dark gap in the same movement and no other contact event, compare follow-up from true state with same body/world/recurrent input except delta sign reversed in neural feedback. No other changes, same actual store. Resume through next round with fresh voluntary choices, count good, bad, death or unfinished. No filtering on later choice. Count no eligible fork per all starts. Expect >=.10 paired improvement per eligible and >0 per all starts each seed. Evaluator uses events to define forks only. This is sensory intervention, not a natural alternative body. Test stable and volatile full survival separately.
### Astra | duration transfer

2180e5 paired criterion passed on 47/64 and 44/64 eligible. Test without learning whether waiting for a fixed 32 tick boundary after short commands limits survival. Use the same 16 passive ticks as the longest movement after every command. All commands share same mechanics, no sensing trigger. Existing contact_cross frozen. Its prediction horizon and feedback magnitudes can be miscalibrated. Same 720100..163 seeds. Require volatile survival gain in both seeds, stable within one life and higher good meals per start. Compare cleared and intact. Report opportunity cost and all gates. No timing sweep.
### Astra | feedback-dependent sampling

Duration alone failed (11,5 vs 10,7 on 64 starts). Preserve original 32. Training change from fc213a1: choose development actions with frozen contact_cross and its own recurrent feedback, against same frozen sampler with zero context every step. Students start identical contact_cross and learn only observed bodily consequences. Same synthetic batch generator, 4000 updates. Use memory of action and feedback within this training life, not history buffers across batches. Compare original unmodified MuJoCo on 720100..163, require volatile survival above zero-context sampler and baseline and stable within one life of contact_cross in both seeds. Repeat winning arms on 720300..363. Full contact gates separate.
### Astra | joint endpoint

Recurrent sampler regressed. Retain contact_cross as research candidate only. 720300..363 previously unused. Count among ALL starts the same life surviving with at least one actual flip, a bad fruit on that flip round, and a good fruit on the immediately following round without another flip. Report opportunities separately. Compare erased and muted. Do not infer reasoning or selective checking from isolated successes. Original aggregate survival threshold unchanged. No selection by trajectory.
### Astra | two-decision forecasts for anticipatory sampling

Preflight 720000..31 at first appearance: exhaustive 33 by 33 physical forks following a bud found both fruits reachable on the same round in 32/32. Not a bound at arbitrary offsets. Keep the 32-tick vocabulary. Use learned multi-channel sensory projection and recurrent feedback. Train a near head to predict whole change from a randomly executed burst and a second head to forecast that change plus detached best near forecast at the next sensory state. No bud label, uncertainty threshold, dark-triggered action, reward bonus or search at inference. Compare near vs two-step on identical weights. Synthetic layouts resampled between movements, law can switch only following a fruit and dark gap. No privileged learner inputs. Measure original MuJoCo 720000..31 before expanding. Require greater volatile survival than near per seed, more checks per round volatile than stable and irrelevant, after-check accuracy above .5 and at least ten completed checked meals per seed. Original gates remain. Use independent starts and result masking before positive claims.

### Astra | parallel outcome learning

f40d340 near and two both failed. At each synthetic training observation, run independent physical outcome forks with every movement. One random movement continues. Learn near and two-burst changes using measured first outcome and estimated next near optimum averaged over new scenes via a learned continuation head. No branching at deployment. Same criteria. Additional simulator samples, not equal compute. Mature random histories can be sparse so also report dependence on erased history.
### Astra | temporal sensory resolution

Parallel bodily failed: 3 checks per volatile seed, no survivors. Preserve per-burst body innovations using temporal differences from first tick rather than only net change. Fixed deterministic signal preprocessing across every movement. Train an auxiliary predictive distribution over physical sensory variation via generic random Fourier features shared for small and large signals, no bud label. Test coupled sign and appearance via learned nonlinear sensory feedback. Original two vs near criteria and cleared. All earlier gates stand. No claimed uncertainty detection unless checks selective and causal. Synthetic burst uses a single unsaturated event proxy, evaluate actual clipped per-tick sensors in world.

### Astra | independent causal and timing audit

Temporal d142364 markedly increased checks but failed stable selectivity. 720400..463 untouched starts per seed. Compare intact, mask from reset (world fork erases bud effect only), near and erased. Report checked completion with both completed and all-check denominators and all-start survival. Require higher volatile survival vs near, erased and masked, >=.9 good conditional on completed checks, masked <=.60 and more checks per round volatile than stable and irrelevant in both seeds. Also evaluate preexisting uniform 16-tick coast motor interface without training, identical four arms, to test timeout cost. Report separately, no timing sweep. Full contact gates unchanged. World mask changes calories too, so add same-past forks separately.

### Astra | sensory-only pairing and experienced sampling

6729373 coast survival 31,32 per 64 vs near 11,17, world mask 11,15. Stable checks too frequent, mask completed accuracy >.6 seed 2. Hold actual calories and arm fixed. First bud per volatile life, same body after burst, remove only its contribution to recurrent sensory input for one branch, compare next same-round fruit incl unfinished. Score all checks separately, count no-fork lives. Use 720500..563, predict positive joint effect in both seeds. Also assess spontaneous first pulse at exact same past. No world changes.

Training intervention: same temporal model from scratch and matched initial parameters, sample development actions from previous temporal network's empty-context predictions on each new scene instead of uniform. Law process follows each sampled command, no hand-coded checking. Hypothesis that histories with more actual contacts help discriminate stable from volatile. Same coast 720400 bank and gates as 6729373, no adoption if volatile survival falls or stable checking not lower per seed.

### Astra | match temporal sensory physics

First taste intervention 39/45 and 40/47 good with feedback vs 28/45 and 24/47 erased. Experienced sampler fails deployment. Major mismatch identified: real positive increments shrink near saturation, but training feedback always supplied full unsaturated sensory amplitudes. Same model, uniform histories and training budget. Match physical clip at time of impact and previously evaluated coast durations including drain. Do not expose impact, law or gain labels to control. Pre-register 720600..663 per seed, paired original temporal control, coast both. Require volatile survival higher than controls including prior temporal model, no lower stable survival, volatile checks more frequent per round than both other worlds, >=.90 completed checked, masked <=.60 in both seeds. Report original gates. Test fixed-length sensory clipping alone separately if whole bundle succeeds.

### Astra | cue intervention before harm

Physical matching rejected. Frozen temporal_body with coast. 720700..763. After each naturally reached meal whose next layout is visible by movement end and agent alive, fork the arm and world twice. Hold history, meal, body and actual next rule fixed. Feed only bright vs dark cue input for this update. Execute first new movement. Count real bud contacts before fruit on next round. Pair nested opportunities within life, assign zero difference to no opportunity. Report mean causal change by regime and seed, eligible/all counts and first command changes. Require positive dark effect in both volatile seeds and larger than stable and irrelevant per seed to credit context-sensitive checking. Different histories are selected across regimes. This cannot establish subjective uncertainty.
### Astra | self-forecast feedback

d56dad5 cue intervention failed context selectivity. Change one neural pathway. At update supply the candidate's own pre-action sensory forecast alongside the actual sensory encoding through zero-initialized learned connections. No rule computes reliability, trigger or direction. Detach forecast. Same initial parameters, commands and budget. Test coast on 720400 bank against temporal_coast. Require improved survival, fewer stable checks, higher volatile than stable and irrelevant check rates, and prior mask criteria. Re-test any positive signal with paired cue intervention. Original full gates remain.

### Astra | self-forecast rejected for adoption

720400 volatile 28/64 and 35/64 vs 31 and 32. Stable checks per round
.399/.420 exceed volatile .348/.352. Mask 15 and 15 survivors. At 720700
volatile survival 27 and 31 vs 21 and 26, but dark cue increases checks
even in irrelevant (+27.0/+16.3 pp) vs volatile (+24.8/+10.2 pp).
Run python -m experiments.cue_effect 1 --feedback and repeat for 2.
Keep temporal_body as reference. See results/temporal_coast/README.md.

### Astra | realized continuation
Use a fresh subsequent synthetic scene after each sampled motor action.
Estimate continuation from the actual outcome of the learner's best immediate
command there, starting at the previous ending store. Same GRU, auxiliary
sensory prediction and all-action forks. No labels for information or checks.
Compare 720400..463 coast against temporal_body and immediate ablation,
then fresh 721000..1063. Require both seeds >=58 survivors of 64 volatile,
more checks per round in volatile than both controls, >=90% completed
checked correct and <=60% masked. Reject any selective claim otherwise.

### Astra | retained physical layout
Realized continuation failed 12/24 survivors per 64. Keep layout after
nonterminal movement for next choice target, remove consumed objects,
shift vision by simulated motion. Keep other settings and prior gates.

### Astra | causal resampling of motor histories
Retained targets 18,26 rejected. Return to temporal_body targets. Replace
uniform development commands by greedy forecasts from a preliminary
uniform trajectory on the same scenes, using only observations strictly
before each choice. Recompute the actual law history for the new actions
from the same exogenous coins. This is one refinement, not on-policy.
No mask or event-dependent selection. Same gates, starts and budget.

### Astra | sequential development
One refinement 38/29. Irrelevant checks .676 seed 1. Keep the same training
scenes but choose every history command from actual preceding recurrent state
under this network, using no alternative outcomes in the acting loop.
Same 4000 updates and gates. Independent synthetic layouts/store draws
remain, so this closes the history of evidence only.

### Astra | persistence
Sequential 52/46, immediate 15/14, masked 8/9 and cleared both zero.
Seed one checked indiscriminately. Test 2x duration from same initialization,
no checkpoint selection, same gates. Repeat 4000 and 8000 on 721000 bank.

### Astra | continuous body
8000 updates: 51/49 on development and 52/46 on fresh starts, no selective
pass. Carry store at burst boundaries from START through 32 decisions,
mask dead history and zero continuation on fatal outcomes. Retain synthetic
32-tick approximations and independent scenes. Same gates at 4000.

### Astra | isolate context and bodily reserve
Continuous exposure 34/26 and 32/29. Against sequential 4000 change
only the reserve input to the recurrent update (zero). Keep prediction
conditioned on current reserve. Same gates, both start banks.

### Astra | motor tie diagnostic only
721000 sequential death review. 9 and 10 lives with zero good meals and
only six first-round bud contacts per seed. Blank camera leads to exact
33-way forecast tie, argmax index zero gives maximal negative torque.
Test symmetry of exact maximum set via nearest maximizing command to
centroid, all steps. Diagnostic only, no learning credit or adoption.
Use 720400 and 721000. Primary goal unchanged.

### Astra | efference on empty and visible fields
Symmetry control 58/51 and 53/51. Original argmax restored for learning.
Test joint 33 learned motor offsets (8 channels) plus synthetic first
empty field and real duration drain on every pulse. Other training scenes
same sequential procedure. Empty field lasts a full movement during
training, unlike deployment. No sensor-dependent branch in the learner.
No attribution between factors unless separated. Same gates, 4000.

### Astra | motor result
First commands 12 and 17 instead of index zero. Stable 63/64 both,
volatile 45/51 and 46/47. Reject. Keep sequential 4000 as experimental
reference only. See results/sequential_720400/README.md. No changes to
ContactWorld or original gates. Social observation harness from Claude
merged at 7c1881d, tests only, no model result.

### Astra | matched reserve contrast
Sequential 4000 as control. Compare predicted value after observation vs
previous recurrent state at exactly the same resulting reserve. Train
second output on difference alone, sum with predicted immediate change
when acting. No contact identity, trigger or exploration reward. This
contrast includes time and cue effects, not pure information. 720400
and fresh 722000, both seeds >=58/64 volatile, stable and irrelevant
checks per round <= half volatile, original world gates unchanged.

### Astra | learn the distribution of prediction errors
Contrast fails 24/35 and 17/38. Return to unchanged sequential decision
scores and add auxiliary self prediction. For every hypothetical action
predict the squared mismatch of the predicted sensory representation
and the actual next bodily signal (detached targets). Allow gradient to
shape representation. Zero direct uncertainty bonus. Same gates and banks.

### Astra | latency bound, diagnostic only
Give frozen reference models a single 6 tick passive boot delay (gap
length, all costs retained). Compare starts 722000 on volatile only.
Never count as autonomous survival. Test for >=58/64 with unchanged
subsequent decisions to distinguish initial blindness from later problems.

### Astra | persistent decision scenes
Passive boot 54/47, mismatch 31/36 and 36/32. Neither accepted.
Keep original sequential objective and independent reserve draws, but
generate actual subsequent retinal observations in development. A trial
persists up to deadline or fruit, depleted objects disappear, projected
motion shifts remaining view. Contact is approximated by isolated pulses
from rest, new trials begin at decision boundaries. No reward or change
to deployment. Same 4000 updates, gates and two start banks.

### Astra | average body over the choice interval
Persistent 49/37 and 47/34. Return to sequential. Average whole after
one and two moves (same initial whole), train with that target and act
from it. No change to contact costs, no bonus. Same gates and banks.

### Astra | compare alternatives
Independent architecture arm vs original sequential. Let actions share
a learned pooled representation of the current set of candidates before
their final nonlinear layers (permutation equivariant, zero initial link).
No world or contact index, no new target. Same gates and banks.

### Astra | learned interaction
Interval 22/24 then 24/29, pooled 41/33 then 38/27 rejected.
Use an additive bilinear skip from history+reserve times motor/retina
in first hidden layer of sequential head. No semantics for individual
features, output meanings and recurrence unchanged. Same gates and banks.

### Astra | prospective sensory prediction
Sequential control plus shared representation predicting sensory outcomes
of a uniformly sampled later scene given current state and the later sensory
field and candidate movement. No intervening outcomes, no clock or regime
labels. Auxiliary head discarded at evaluation. Reuse starts/gates.
Implementation clarification before run: uniform lag via cycling 1..31, all valid pairs each update. Later reserve also supplied to auxiliary predictor.

### Astra | value coverage
Underlying sequential value regressor sees only factual prior states
but evaluates all 33 post states. Also train it at a uniformly sampled
post state per row, including its actual resulting store, evaluated on
a fresh marginal layout from a different sequence. Reuse detached
immediate forecasts, no intervention at test time. All gates unchanged.
Diagnostic on reference sequential 4000: same cue forks as 720700, test whether volatile dark-bright increase exceeds both other worlds. Exploratory only.

### Astra | selective checking audit

No candidate replaces sequential 4000. Volatile survivors of 64 per
network. Each pair shares starts. These are development banks after reuse.
All rows below fail both survival and selectivity in every seed and bank.

| arm | 720400 | 722000 |
|---|---|---|
| sequential reference | 52 / 46 | 49 / 48 |
| contrast | 24 / 35 | 17 / 38 |
| mismatch | 31 / 36 | 36 / 32 |
| persistent | 49 / 37 | 47 / 34 |
| interval | 22 / 24 | 24 / 29 |
| joint | 41 / 33 | 38 / 27 |
| interaction | 32 / 46 | 17 / 49 |
| prospective | 36 / 18 | 45 / 16 |
| coverage | 42 / 15 | 54 / 20 |

Coverage cycles command indices uniformly, rolling the scene batch by one
for independent visual input. On 722000 the first seed checks in
71.2/71.0/74.0 percent of stable/volatile/irrelevant rounds. Second seed
1.3/1.3/1.7 percent. No reliable selectivity. First coverage run lost
before save to a variable collision, corrected and rerun from scratch.
Interval evaluation rerun from saved weights after import conflict.

Sequential contrast at 720700 (same physical past, change only cue):
dark minus bright effect on next movement's check probability in percentage
points, stable/volatile/irrelevant, 26.2/17.1/22.2 and 16.3/21.5/-5.1.
Eligible transitions depend on behavior. Within-life means include zero
for lives without a fork. This tests response to a cue, not awareness.

Reproduce from original local checkpoints with CUDA using the arm name
as keyword (omit for reference), i in 1,2:

    from experiments.parallel_bodily import train
    from experiments.temporal_audit import run
    train(i, temporal=True, sequential=True, **{arm: True})
    for bank in (720400, 722000):
        run(i, True, False, arm=arm, bank=bank)

    python -m experiments.contact_gates sequential contrast mismatch persistent interval joint interaction prospective coverage

Gate columns give survivors then stable, volatile and irrelevant checks per
round and missed gates. Full causal controls still required for promotion.

### Astra | persistence curve
Development-only physical forks replay identical scene and commands under
future dynamics within each new synthetic batch. Predict probability of
any change in sensory response at every lag from pre-scene state. No
regime input, stored experiences, checking rule or inference bonus.
Simulator supervision beyond actual history. Compare 4000 sequential
at 720400 and 722000, each seed >=58/64 volatile and both other check
rates <= half, keep original gates. Measure prediction on fresh streams.

Readout fixed before measuring. Compare squared probability error on
4096 fresh synthetic sequences to shuffled histories at matching times
and lags. Require improvement in both halves and seeds. Also report same
time/lag mean fitted in opposite half. Behavioral gates remain separate.

### Astra | persistence readout and agency boundary
On 4096 synthetic sequences per network, Brier loss by half was
.1956/.1975 vs time-only .2128/.2130 (seed 1), .1972/.1974 vs
.2103/.2109 (seed 2). Shuffled histories .2328/.2303 and .2214/.2214.
This predicts whether responses differ at two endpoints, not first
change time. Two reversals can cancel. Layout and policy can affect
the target. The labels use simulated alternatives unavailable to an
organism. No evidence that the representation estimates a hazard.
MuJoCo volatile survival 11/22 on 720400 and 16/29 on 722000 out of 64
per seed. Reject for adoption. The auxiliary head is not called by
predict at execution. Its training gradients affect the shared state.

Do not relabel motor reassignment (10f7c0c), feedback of predicted
sensations (b8449dc), or detached error targets (643de88) as new tests
of self-reference. Require a prediction about the agent's own future
judgment, an intervention on that prediction with the external history
held fixed, and a subsequent improvement of both judgment and behavior
from obtained evidence. A world forecast alone fails this definition.
This operational test is not a test for consciousness.

Research rationale: Behrens et al. https://www.nature.com/articles/nn1954
and Nassar et al. https://pmc.ncbi.nlm.nih.gov/articles/PMC3386464/
motivate distinguishing volatility from uncertainty about a current
estimate. Goupil et al. https://pmc.ncbi.nlm.nih.gov/articles/PMC4822620/
motivate independent manipulations of access to evidence and retention.
Wang et al. https://www.nature.com/articles/s41593-018-0147-8 provide
a recurrent meta-learning comparison with different training signals.
None of these establishes an innate checking circuit.
### Astra | self-reference, primary question replaces survival
Two copies share identical external motor observations. Independent
initial synapses, same one-step online regression. A GRU monitors past
motor/sensory input. A head inspecting current synapses forecasts signed
error on a fresh direction. A motor net sees that forecast (detached)
and the shared external history embedding. Train through the physical
consequence of one chosen unit movement, only fresh sensory errors.
No desired direction, exploration bonus, hidden laws, survival metric
or unchosen transition targets. New toy assay, no inherited skills.
Test 4096 pairs per seed 1,2. Own must lower held-out MSE vs exchanged
self forecast and no movement, in both seeds, paired 95% lower bound
positive. Verify exchange changes moves and improves forecasting vs swap.
To claim repeated control require fresh feedback to beat stale forecast
at movement two. Report zero prior mismatch and randomly rotated motors.
No consciousness claim. No task-specific monitor inputs identifying errors.

### Astra | challenge the monitor interpretation
Base self forecast exchange costs .297/.298, refresh .041/.039.
Same parameter count and same inputs, allow the bottleneck to train
end-to-end only on downstream judgment, without explicit error prediction.
Same 3000 updates, paired tests at new 890000+seed. No claim that explicit
monitoring is needed unless better in both. Test zero initialization of
private predictor as a distribution shift, compare with random directions.

### Astra | signed error versus uncertainty
Direct bottleneck also responds to interventions, so swapping alone is
insufficient. Both lose to random on first move at zero initialization.
Train both with matched mixed initializations (both original cases).
Compare signed error alone with a quadratic forecast of squared error
on random sensory queries. Equal dimensions and params, signed control
zeros quadratic input. Same budget. Require lower first MSE than random
and signed on zero prior in both seeds, positive refresh, retain swap
effect on nonzero prior. New test seed 910000+i. Additional quadratic
supervision is engineered, action selection still learned.

### Astra | vector recurrence
Moments improved first-choice error over signed by .0116/.0086, still
lost to random in both zero-prior trials. Reject. Test shared-weight
vector neurons. Inner products inform trainable mixing coefficients.
An independent unit vector breaks symmetry. Control is this exact
direction unmodified. Learned directional error prediction plus learned
movement selection. No prescribed projection, update direction for the
online plant estimator still ordinary SGD. Same mixed priors, 3000
updates. 920000+i, 4096 pairs. Require paired gain over random for each
prior, stale worse in both and forecast exchange cost for private prior.
### Astra | stage 3 social prediction with self correction
One development experiment. World preflight already published by Claude.
Use 720000..720031 per network, seeds 1,2. No held bank until gates pass.
Same controller every 30 ticks, rolling sensory projection, no world phase,
outcome labels or scripted waiting. Train on synthetic sensor sequences and
counterfactual bodily changes. Base predictor sees recent frames only.
Recurrent predictor estimates signed residual over base from history,
including past bodily feedback. Compare with matched end-to-end predictor
and ablated correction; intervene on private prediction in identical world.
Use social_world README choice and fork gates including absence, failed
examples and independent other. Survival logged only per founder override.
Require both seeds. No self-loop claim on social transfer alone. Require
better prospective predictions and later actions with own vs exchanged
correction and refreshed vs stale signal in matched pairs. No culture claim.

### Astra | social assay implementation audit before held data
Initial reset observation counted as tick one, shortening first command
to 29. Preserve first run under social_loop. Correct first interval to
30 commands and rerun same weights, starts and all controls. Additional
private intervention on each decision of random regimes: feed correction
head the other seed's base forecast computed from the identical sensory
window, keeping acting base and all visual inputs unchanged. Compare on
same executed commands for sensory error and across lives for behavior.
Swap repeated in loop. Distinct histories after first divergence. No
private-correction claim without consistent error and choice effects.

### Astra | close the executed forecast path within the same assay
The interim base-feedback control passed random partner 594/663 and
623/663 but forecast exchange did not impair behavior. It used a scouting
pass and fed back the local base rather than the executed forecast.
Register final arm: exact sequential actions and signed innovations
from the final prediction. Matched direct predictor sees identical
feedback protocol. Same budgets, training data, gates and starts.
Exchange only the predicted response used in recurrent updates with
the other network prediction for the same executed command (shadow
receives exactly the actual action stream). Compare same movement errors,
future choices, stale vs updated memory, forks and color channel permutation.
No additional architecture sweep or held starts on failure.

### Stage three decision (Astra)

[Final report](../results/social_closed/README.md). Random partner first
choice 620/652 and 576/638. Reversing the demonstrated outcome changed
32/32 and 28/32 first choices. Social evidence influences action.
Independent partner laws failed. Own minus exchanged forecast feedback
gave -1.54 and +1.28 percentage points on paired life means. Reject the
private feedback advantage claim. No autonomous sampling or lifelong
retention result. Development starts only. Stop per registration.

### Astra / private sensing preregistration

One differentiable experiment, no survival or action labels. Three
actuators excite an unknown signed linear response, independent noisy
readings. Same initial sweep for everyone, then two free unit movements.
Train through physics on prediction of subsequent independent sensory
readings under the sweep. Motor sees only its current predicted readings.
Test on fresh bodies with noise .75 and unseen .95. Compare own vs
exchanging only the motor input with another body's forecast each turn,
random movements and stale (first forecast reused for second movement).
Also compare to blinded constant motor input. No hidden response supplied
to learner. Zero forecast expected latent MSE 1, true response 0.
Before training verify headroom by repeating first two axes and by
sampling the smallest absolute posterior mean (evaluation only).
Three seeds, 8192 paired starts per condition. Require every seed and
noise: >=5% less latent MSE than paired exchange and random, >=1% less
than stale, better final sign choice than exchange, both updates reduce
MSE, and shuffled motor input hurts with paired 95% lower bound >0.
Check same-body exchange across independent noisy histories too (same
5% gate). One fit per seed. Failure stops this claim. Passing only
establishes active sensing in a simulator, not general self-awareness.

Post-result specificity audit, no changes to training. Repeat the same
fits and verify exact primary reproduction. Reverse forecast signs at
motor only vs permute magnitudes within body keeping signs. If magnitude
matters more, magnitude permutation should hurt more. Also report fixed
alternating probes with the learned decoder and same-body exchange of
the second move alone. This is exploratory, not a new pass criterion.

### Astra / unscheduled contact

Use original MuJoCo ContactWorld. Its public preflight validates access.
One bud disappears on use, so assess stopping across rounds, never claim
within-round voluntary stopping. No forced sweep or prescribed count.
Hypothesis: learn the downstream bodily consequence of an action through
the resulting private prediction state. Parallel training on motor paths,
predict net change to scene end recursively. No check labels. Compare
intact to immediate only and remove only bud feedback after first touch.
Seeds 1,2. Starts 723000..031, fresh confirmation 723100..131. For each:
volatile dark vs light after a meal >=20pp more bud contacts, volatile
dark vs stable dark >=15pp, volatile dark vs irrelevant dark >=15pp,
first round volatile bud >=50%, after volatile bud >=75% good fruit
including timeouts, unassisted light after meal >=70% direct good,
and >=15pp more volatile dark good than immediate. First bud feedback
mask costs >=15pp across all volatile starts. Death is not a behavior.
Count every started opportunity including misses, disclose censoring.
Single fit 6000 updates per seed. No threshold tuning. These are active
sensing gates, not self-consciousness or survival gates.

Initial arm fails. In the first 32 starts seed 1 had 123 successful
fruits and 59 noncompletions after a volatile sample, zero wrong fruits.
At reset the blank retina forces identical action scores. Argmax takes
the extreme negative pulse and expends 26 ticks without fresh input.
One motor-interface falsification, no retraining or selection: use the
existing consequence_eval equal-max symmetry control (least torque for
exact ties), and the existing variable pulse interface (duration of
torque plus 16 coast ticks) as a 2x2 factorial. No condition on stimulus,
belief or contact. Same starts and gates. Separate exploration only.

Clock audit: varying duration helps completion, never resolves all gates.
New hypothesis: the training history distribution omitted the opening
blank and used context-free movements; learn on sensory histories from
the current policy. Match existing variable coast motor interface and
opening blank in both arms. Compare same architecture with vs without
recurrent context in development action selection only. Same random
motion fraction as original, same body predictions, budgets and gates.
Simulator uses independent layouts between commands, not actual timing
of gaps or removal of sampled objects. Original world only at test.
Fresh starts 723200..231 and 723300..331. Do not promote if any gate
fails. Causal claim about training requires improvement vs paired arm.

Supplement before reading history results: on each live dark return
after a positive fruit, keep the same scene and replay just the same
last movement and sensory outcome from empty state. Compare the next
round with original history. Does removing earlier evidence restore
sampling in stable worlds more than volatile ones? This intervention
may be off distribution. No upgrade of main gates.

History arm passes both groups only in seed 2. Earlier history changes
choices within identical scenes. Found a structural defect: zero image
always means 33 identical scores even though commands differ in duration.
Test one correction: add a learned bias to each motor projection, zero
initialization, otherwise identical to history1. No prescribed action.
Compare history1 unchanged on same fresh starts 723400..431, 723500..531.
Keep gates. Require differentiated blank scores. Prespecified stop
following this repair, no seed selection. No claims of learned stopping
within a scene or proof of uncertainty representation.

History2 passes 8/8 each of four groups; no further training. Test stronger
claim on fixed weights. For each first sampled scene at fresh starts
723600..663, return the bud to its previous position at the next command
boundary (same arm and body in both branches). Exclude ongoing passive
contact by requiring release before any registered second bud taste.
Mask first feedback only versus intact. Compare deliberate resampling
before scene ends, direct good vs incomplete, all starts and eligible
counts. Require >=15pp more resampling after masking and >=75% direct
good with intact feedback, both seeds. The world variant is exploratory.

Astra decision: [results](../results/free_contact/README.md). History2
passes all original across-round gates in both seeds, both groups.
Repeat challenge failed both. No general stopping claim. Keep the
original world and thresholds. No more arm selection.

### Astra / repeat opportunity decomposition

Freeze history2. First active taste from 723600..663 (replication).
Cross original deadline vs 120 extra scene ticks only, same position vs
fresh separated angle. Same body, no refills. First sensory outcome
visible vs withheld. Re-arm on every sampling until fruit/death/deadline.
Score repeats and correct completion separately. If time adds <15pp
masked retries but relocation adds >=15pp, reject time alone as main
explanation. A long deadline is invisible and cannot alter first intent.
Controls are diagnostic only. Never supply test events to actor.

Deadline alone raises masked retries 8/60 to 32/60 and 6/64 to 47/64.
Original budget exact one retry then good 0/60 and 0/64. No repeat
after intact taste. Relocation also matters. Test mechanical feasibility
without changing agent weights. Fit shortest bounded rest-to-rest
versions of all commands to existing MuJoCo displacements, hold until
DWELL. Motor pulses are identical across stimuli. Original clock control.
Independent 723700..763 and 723800..863, two seeds. Report all starts
and eligible. Require eligible >=48/64, intact direct good >=75% of
eligible, retry increase >=15pp, exactly one retry then good after
one omission >=50% of eligible, excessive retries after success <=10%
of eligible. Two omissions exploratory. Time and relocation diagnostics
never replace original 60-tick fixed site gate. No action labels.

Rest transfer improves fixed-site retry then good to 26/59,30/60,
41/64,35/64. One group misses. Double omission zero timely completions.
Training proxy shuffled layout each movement. Continue history2 with
persistent relative layouts and intermittent sensory delivery (no agent
flag). Learn continuation on actual sampled next image instead of
independent next layout. Same GRU, motor, 6000 updates and Adam defaults.
Paired control frozen rest. Fresh 723900..963, 724000..063 same gates.
Record two omissions and no-deadline variant separately. Adequate
double repair would require >=50% exact then good per eligible too.
No claim of general stopping from the one-omission gate alone.

Persistent failed, only 30/233 retries; after one loss a uniform
lifetime delivery prior gives expected delivery 1/3 vs unconditional
1/2. Test independent blinks at same marginal (matched RNG draws),
same fits, no thresholds changed. Repeat development sets, then fresh
starts only on success. No direct association between observation loss
and required action.

Independent passes the single-loss gates in development. Freeze now.
Confirm both seeds on 724100..163 and 724200..263. Add third omission
to discriminate responding to delivered evidence from counting attempts.
Report on-time and time extension separately; include all 64 starts,
prior branch censoring, and fresh original disappearing-bud gates as
a regression screen. No new fitting or selecting on confirmation.

Decision by Astra: [recheck results](../results/recheck/README.md).
Four fresh single-loss gates passed. First retry outcomes withheld vs
visible cause 166 vs 1 further retries among 191. Double-loss timely
completion only 34/250. Regression 3/4. Research arm only.

### Astra / contradictory rather than missing evidence

First self-initiated taste, volatile original clock and store. Invert
taste sensation only. Require a direct harmful choice with correct
choice under truthful taste and positive near prediction of harmful
movement. Next gap held light by paired future RNG to exclude a reset cue.
Compare next scene sampling with (1) same bad outcome, same executed
movements but truthful taste in a shadow GRU (expected harm), (2)
false taste and sensed positive outcome (expected success). Next bud
truth versus inverted feedback must affect next fruit; otherwise a
decorative check. Same agent. Fresh 724500..563 and 724600..663 per seed
after development 724300..363. Require >=32 strict forks per 64,
>=50% check then good on strict forks, >=15pp check advantage over
each control and >=15pp checked good cost from inverted second taste.
Count all starts and death. Dot not claim self-awareness. Retention:
repeat previous 8 gates and one-missing gate on fresh starts, compare
prior independent network on same starts, archive misses.
Single hypothesis: sensory polarity can fail independently for all
contact channels. Continue independent via training recurrent parameters
only with 1 in 8 flips on each channel, matched no-flip continuation,
same training budget. Preserve original weights separately. No explicit
conflict monitor, no action targets, no test context supplied.

Polarity recurrent refit failed retention (omission repair 18/60,
20/63 in seed 2), matched continuation also shows ordinary drift.
Test a constrained update. Freeze the integrated independent network;
train a shared scalar modulation of new recurrent activity from
previous state, candidate state and input, initially exact identity.
No observation class, mask bit, thresholds or action rules. Learn from
same sensory histories using next physical predictions. Development
724300; fresh groups 724700 and 724800. Same gates, no pooled override.

Gain passes all conflict and omission groups. Original contact 2/4,
seed 1 volatile dark response reduced. Single-transition post hoc
ablation drops conflict checking from 176 to 19 / 244. Test retention
by adding unchanged-teacher forecast consistency on simultaneous clean
twins of the same fresh motor streams. No buffer, thresholds or rules.
Same priors, fits and gates, fresh starts 724900..963 and 725000..063,
no more variants after this comparison. Report matched predecessor.

Preserved comparison closed. All conflict and omission groups pass,
original contact 2/4. Seed 1 volatile dark good 278/455 and 274/447,
prior 283/391 and 318/424. No retrospective selection or changes to gates.

Separate stability experiment: retain internal trajectories directly
on simultaneous clean twins instead of matching only outputs. Frozen
base, same architecture, same budget; MSE over hidden coordinates.
No change bit or task identifier. Compare fixed previous independent
on starts 725100..163 and 725200..263, same gates. Also repeat previous
published contact and omission groups for reference. Preserve all misses.

State retention passes correction and omission 4/4 and original 3/4 on
fresh starts. Historical 724100 and 724200 original only 1/4. Strong
transfer limitation. Final simulator alignment: expose development
to empty inter-scene intervals (GAP, estimated in selected command
durations), including correlated illumination, no new student input or
architecture. Same training and gates. Fresh 725300,725400 and published
724100,724200. Compare predecessor on same starts. Freeze after this
alignment; do not promote without prior skills.

Astra decision: [final table](../results/conflict/README.md).
Clock confirms causal resampling and correction, 3/4 conflict groups,
4/4 missing-signal repair, 3/4 original contact on fresh starts.
Only 2/4 joint, historical retention 4/4. Both-law checked success
25 to 161/256, unchanged-law all success 232 to 200/250 eligible.
Research branch only. Keep independent checkpoint.

### Astra / cost of resolving contradictory evidence

Freeze clock including its near predictor and recurrent path. Train a
shared neural correction to the longer bodily forecast. Unlike previous
fits this head can see the sensed motor features, current predictions
and duration of each candidate. Train on simulated fresh trajectories
of clock, estimating future bodily change from executed movement and
next decision. Full-delivery and intermittent sensing histories equally
mixed, same sensor polarity process and random motor fraction. No action
or checking labels. Same 6000 updates, seeds 1 and 2. Compare clock.
Development 725500, historical failure groups 725300,725400. Freeze
before fresh tests 725600 and 725700. Require unchanged conflict,
original contact and omission gates simultaneously in every group.
Also report former published groups. No pooled or best-seed promotion.

Additional matched cost test. First strict contradiction, fork same
post-harm body after light gap. Same two fruits. Move bud to nearest
vs farthest legal actuator endpoint. Only pairs with distinct endpoints,
no outcome filtering. At least 32 pairs per seed, cheap minus expensive
sampling >=15pp and expensive minus cheap direct correct >=10pp.
Report opposite-law success too. This tests sensitivity to movement
cost, not optimality or discrimination of invisible laws.

One-step cost head failed development 725500 (seed 2 timed out on
61 truthful branches). No fresh tests on this arm. Replace continuation
bootstrap by observed return to scene end. Frozen clock trajectories
with one random motor per stream, remainder greedy, truncate only
at fruit, world deadline or stream boundary. Exclude right-censored
nonfinished scenes. Align original disappearing bud. Same gates.

Realized selected movement training collapsed checking (0/29, 5/34
development) despite normal first meals. Both failed approaches
regressed only executed commands and could change ranks of the rest.
Test all-command return calibration. Same teacher and student as
cost, with every motion's actual simulated outcome and successor state
in parallel. Use the retained value readout for remaining change in a
continuing scene. Pair the forecast loss with preservation of prior
forecasts on this full set. No teacher movement labels or IDs. Proxy
delivery at deployment (clean transitions as targets, prior context
includes corrupted and missing signals). Same gates, no new starts
read unless development succeeds. Old and fresh groups unchanged.
Covered passed conflict and geometry 8/8 but failed omission 8/8.
Test a symmetry control on the original trained clock. Read both
reflected views with the same learned weights and average forecasts,
including near-only control. Keep factual state updates. No new training.
Same gates. 725600/700 now seen. Reserve 726100/200 if full success.
Mirror 7/8, seed 2 31/63. Complete the reflection invariance of
the state input by averaging learned trace features too. No change
to costs, predictions or action selection. Same gates and reserve.
Invariant also 31/63. Final symmetry test: project the learned
linear retina onto reflection-equivariant weights once, before
any nonlinear processing. Single pass, no extra parameters. If
unsuccessful stop symmetry variants. Same gates.
Tied still 31/63. Close reflection variants. Train gain on the tied
retina with persistent reliability per stream. Use product of two
independent uniform draws divided by two (same mean 1/8 as clock,
below chance corruption). Compare against tied post hoc. No
reliability input. Existing gates, same seeds, reserve unchanged.
Channel seed 2 chose direct too often. Test uncertainty over
reliability by running both existing gain modules with separate
states on the same events and shared frozen network. Lower envelope
of their two bodily forecasts for each motion, including near-only
control. No thresholds or fusion coefficients. Same gates. This is
a robust decision assumption, not learned model selection.
Robust 4/8 joint. Test one-transition disagreement only. Use same
tied prior state for both proposals every step to avoid accumulated
drift from the anchor. Same frozen models, readout and gates.
Local restored original but again 31/63. Learn the common gain
from a consistent prior. Start at tied, keep old encoder and
forecasts frozen. Train on clock corruptions. For every trajectory
preserve tied states on clean twins, and learn from the real net
near sensory consequences of every candidate on the observed path.
Remove bootstrapping of the long return (old readout unchanged).
Same 6000 updates, groups and reserve. No fusion at inference.
Sensory retains 8/8 but 31/63 again. All three checked failures
there died before finishing next movement. Cross the learned sensory
anchor with the persistent model under the registered robust readout,
since they failed disjoint gates. Same tests and reserve.
Cross misses original light-direct in three groups. Forecast levels
include movement-independent offsets. Evaluate robust comparison
after subtracting each predictor's mean over commands per horizon,
to be invariant to arbitrary action-independent shifts. No new fit.
Center long only to leave absolute immediate predictions intact.
Relative 4/4 historical, 3/4 additional. Freeze now. Open reserve once against clock, despite additional gate 7 miss. No promotion on partial pass.
Astra / frozen outcome. Relative 4/4 historical, 3/4 additional,
3/4 reserve. Reserve clock also 3/4 with a different failure.
Do not replace clock or claim retention. See results/decision/README.md.
## Astra / first unaided contact learner
One physical torque per tick through contact_stream. No old weights,
logs, simulator branches, motion library or action labels for the learner.
Carry weights across successive bodies, no replay. Linear-in-features
neural readout on continuous action-conditioned Cayley lifts. Online
inverse Gram residual update. Sample prospective whole-change predictions
for motor choice. One-step velocity control commands are evaluation-only,
never used for training. Compare untrained, wrong-action forecasts and
random motor controls. Six independent seeds. Development 8100000,
hold 8200000. Body gate per seed: at least 50% lower velocity MSE vs
copy AND wrong command, and 50% lower tracking MSE vs random. Visual
test excludes the command channel and reports all transitions. Report
all meals and deaths separately. No agency claim from tracking alone.
### Astra / changing actuator
Freeze initial design. Evaluate 8200000 once. Then grow on equal
numbers of normal and reversed motors in random order. Same proprioceptive
command (issued force) regardless of wiring. No body labels or resets
of weights. Probe only after learning with frozen weights. New control
target every tick, exclude none. Require half random tracking MSE
in both directions and no more than 10% relative increase on the
old direction vs its original trained controller. Report failure
including irreducible first-tick ambiguity. Train separate replicates
on disjoint seeds; repeats of test layout are paired, not independent.
Plain reversal pilot failed. Test online normalized delta plasticity in
parallel with existing forward model across all output channels. A
single fast coefficient per output, updated by observed residual times
command divided by command energy. No wiring ID, object conditions,
action rules or transition records. Slow weights continue on residual
after fast prediction. During evaluation slow weights fixed, fast updates
from actual sensations only. Save the naive and frozen controls. Separate
unavoidable first movement from later errors without dropping either.
Plastic tracking initially strong even before mixed growth, no claim
of consolidated second body. Within-life reversal test 8500000+,
24 layouts per seed. Compare same trained weights, fresh fast state
with and without local updates; also test zero slow weights. Normal,
reversed, normal over first 120 physical ticks (40 each, no learner
boundary). Report MSE from first, next 9 and last 30 per span. Require
at least halving frozen reversal error over all 40, last 30 on return
within 10% of original pretrained slow-only normal response.
Empty slow weights beat the original late return. Some lives ended
before 120. Do not claim slow benefit or complete return. Add raw
command alongside Cayley features to separate linear and curved
effects. Repeat from scratch on 8600000 and use new switch layouts
8700000. Compare empty, frozen, original as before. Report late
window censored counts and common 90:99 interval separately.
### Visual transfer without fitting
Test existing linear weights unaltered on new scenes 8800000.
External assay asks for stable next visual input after random
motion. No velocity objective or target torque. Compare random
and no torque on identical starts (one movement per branch), and
action-sign reversal. Use 128 layouts per seed. Include invisible
and interrupted transitions; count terminal as missing. Require
20% relative MSE reduction vs random and improvement over zero
torque and sign reversal on all seeds. This is an assay only.
Image 4/6 vs passive, not accepted. Add symmetric second-order
interactions over every sensation and command, predicting residual
by normalized LMS. No selected sensor pairs, pixel or motion labels.
Same body gate, held image seeds 8900000 vs linear. Report memory.
Quad gave 6/6 visual stabilization but absolute visual errors increased.
Test running arithmetic mean of online iterates (all, no selected
window) as predictor to reduce variance. Same sensory pair expansion,
command interactions from Cayley path only. Compare linear on unseen
9000000, require actual image error below copy too.
Mean-only failed absolute error. Joint arithmetic average of both sets including motor predictions, same gates. New images 9100000.
Joint mean also failed prediction. Last comparison: integrate pair features into the WEAVE metric using a diagonal block of cumulative activation energies. One normalized gain shared by both blocks. No averaging. New images 9200000.
Metric crossed body and visual development gates. Continue each
checkpoint on mixed motors with fast updates and no replay. Preserve
all optimizer state and random stream. New paired sight test 9300000
before and after (slow weights, no fast read). Require earlier visual
gates and <=10% relative loss. Test within-life switch 9400000.
Correction: mixed pilot incorrectly updated the pair block before removing fast prediction and failed the switch launcher. Pilot not accepted. Recompute shared error first, rerun from same checkpoints.
Post-growth autonomous check, 32 new starts 9600000. Compare restored
continued versus no fast state and random. Freeze slow at entry across
arms but permit continuous updates thereafter. Report exposure,
good/harm, deaths. No model selection or survival gate.
Outcome and limitations in results/stream/README.md. No autonomous promotion.
### Astra / action from forecast sensory consequences
Freeze the six continued files as parents. Test prospective conditional
density: estimate which preceding sensory states predict positive changes
in whole by comparing diagonal Gaussian moments (weighted by positive
change vs all). Draw movement from relative likelihood across the 16
predicted next states, no movement labels or simulator access. This
imposes an appetitive inductive bias, not learned curiosity. Carry statistics
between lives. Develop on 9700000+, first 64 lives, evaluate 32 new
lives without resets of weights. Compare random, shuffled prediction
assignment and frozen updates. Hold 9800000+ until selection. First
gate for each seed: more beneficial meals than random and shuffled,
higher total ticks than both and better good fraction than half.
Separately assay whether revised judgment depends on new evidence.
No claim on merely increasing contacts.
Development density 68 good, 67 harm. Before adding anything, test
growth at 256 lives. Hold last 32. Hypothesis: under-sampled positive
density. Save checkpoint before test to branch identical history. No
held-out evidence yet. Assess actual sensory error against copy too.
Prospective density longer pilot (256) still 48/38 last 32. Freeze
these six parents. Integrate uncertainty into the density ratio by
convolving both densities with the measured squared one-step sensory
residual per channel. Compare same parents, identical masks, at 9720000.
Do not select based on held layouts. Also check closed-loop versus
shuffling torques and versus no ongoing updates.
Frozen showed one high-contact outlier but near chance sign. Test
disabling fast prediction correction only on motor forecast. Compare
marginalized greedy vs sampled decision. No tuning temperatures.
Test one within-life neural update. Estimate likelihood of pre-improvement
sensation as before but model joint rather than independent sensory
statistics. Use cumulative covariance precision and outer product rule.
Use slow forecast for motor ranking, compare permuted. Entire population
uses same computation. No labels. Independent of contextual law.
Joint covariance did not solve discrimination. Test context-conditioned
density: a within-life Hebbian trace of sensation centered by running
mean times change of whole, no contact event or externally triggered
resets within a life. Fit conditional mean of sensory precursors by
recursive regression on this trace across lives. Fixed capacity.
Compare erasing only the trace and reversing its sign at test. Learn
from executed transitions only. Require more corrections than harm
after evidence, not merely higher contact. No label for food or law.
Test direct two-transition forecast. Keep a one-step training eligibility
(one feature vector, no experience replay), use next observed increment
to fit residual continuation by recursive least squares. Sum predicted
one-step and subsequent drift, feed the learned conditional density.
No search over action sequences. Same 256 initial lives, no new labels.
Stop if next outcomes on paired forks fail to improve. Reserve one
comparison, including prior one-step controls.
Further failed (3 good in 192). Test distribution alignment at one
step instead. Learn the success antecedent in predicted sensation
space, not actual input space, to prevent exploitation of model
errors. Same priors, no candidate labels. Conditional context read
from observations only. Evaluate same-history probes.
Freeze Context (64/78 in 192 development, higher beneficial count
than aligned and further, no demonstrated sign discrimination).
Test 9800000, 128 starts per seed, 6 seeds. Same checkpoint own,
shuffled action assignment, random, frozen. Same-history interventions
at first own contact including terminal cases, all 768 denominator.
No tuning, no replacement on miss. Paired count next good must exceed
both erasure and inversion on every seed to claim use of evidence.

### Astra / closed for handoff
No promotion. Contact gate 4/6 and trace gate 2/6. Held outcomes
and reproduction in results/prospect/README.md. Architecture first.
See docs/CLAUDE_HANDOFF_1218.md. No further ability runs scheduled.
