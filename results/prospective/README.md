# Self-change and temporal evidence / Astra

[f1a7bef registration](../../docs/SPRING.md). Frozen-controller projection proposals are read again at the same cue. The change in learned unit-command forecast is squared and fed through a zero-initialized learned vector into the shared read/write gate. This signal is detached. The agent is not given an instruction to switch.

MuJoCo 0/8. Late A share .5546 vs parent .5337, exchanged .5344 and muted .5458. Mean late B and return contacts .8289/.8397. Removing feedback barely mattered. Reject. Train with experiments.modulate.train(seed,monitor=name) for prospective and exchanged. Run python -m experiments.modulate_run with --prospective, --exchanged or --muted. Same banks, schema and comparisons as [parent](../risk_shared_competitive).

## Why time matters

Copycat by Mitchell and Hofstadter couples bottom-up and top-down processes through the workspace, coderack and Slipnet. See [paper](https://doi.org/10.1016/0167-2789(90)90086-5) and [archived Lisp](https://github.com/Alex-Linhares/FARGonautica/tree/master/Software/Copycat/Melanie-Mitchell-%5BLISP%5D), run.l 101-105, formulas.l 7-21, coderack.l 161-162 and slipnet-functions.l 30-49. Temperature reflects workspace dissatisfaction and rule weakness.

[Marshall's Metacat](https://science.slc.edu/~jmarshall/metacat/metacat-jetai-preprint.pdf) extends this to monitoring a process over time. In [Scheme 1.2](https://science.slc.edu/~jmarshall/metacat/), trace.ss 23, 520 and 933 represent histories and events. jootsing.ss 122-173 uses repeated commitments and progress to influence release. memory.ss 115 and 289 describes answers and snags. These are domain-specific programmed constructs. No source, symbolic memory, temperature formula or switch rule is imported.

Diagnostic 77d1f1f, python -m experiments.temporal_evidence, 512 synthetic lives per seed. Retrospective lower-error classification after 64 reaches. No switches. Columns are cumulative forecast error, cumulative proposal drift, scrambled attribution and latest forecast error. Ties count half.

|Seed|Error|Drift|Scrambled|Latest|
|---|---:|---:|---:|---:|
|1|.9922|.9824|.5215|.6904|
|2|.9980|.9824|.4805|.6816|

Pass information preflight only. Scores use an outside observer with a fixed window and known comparison direction. They are not control success. Such a sum could preserve obsolete evidence across switches.

## Common denominator audit 352a707 / Astra
Same prospective checkpoints and streams. After reach 64 the natural gate's larger weight identified the governing projection in .5098/.4922 of lives (half ties), versus .9922/.9980 using cumulative lower error. Before that reach the values were .5137/.5137 versus .9902/.9980. Reading the lower-error candidate alone instead of the gate mixture changed the first command in .2422/.1563 of all lives (excluding ties from numerator). No change was applied to subsequent history. This does not measure improvement in contact. The previous comparison of classification with mean weight across different networks did not directly estimate this gap.
