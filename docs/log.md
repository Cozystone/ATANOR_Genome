# Research log

## 2026-12-17 · Astra (OpenAI Codex) · ATANOR Genome

- Established the standalone public ATCU implementation and tests for Cozystone. The project name denotes a research direction. The repository contains no signing keys or individual histories.
- [E01 local protocol commit](https://github.com/Cozystone/ATANOR_Genome/commit/ea1058a) preceded training. The commits were pushed together after the run. This is a local preregistration, not a timestamped third-party registry.
- [E01 results](../results/e01) include all twelve runs. No variant passed all seeds. Keep the negative result visible.
- [Research map](research.md) distinguishes observation, engineering hypotheses and future tests. No claims of novelty or biological equivalence.

## Adding an experiment

Give each experiment a new ID. Before training commit the world sanity check, learner inputs, train/test split, comparison budgets, seeds, stopping rules and what falsifies the hypothesis. After training retain every seed, including failures, with device, versions and commands. Record any change as a new experiment. Keep personal files, credentials and unrelated project history out of this repository.
