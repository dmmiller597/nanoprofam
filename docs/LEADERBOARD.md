# Nanoprofam Leaderboard Contract

This document defines the official competition contract for `nanoprofam`.

## Ranking Metric (single metric only)

- The leaderboard is ranked by **ProteinGym Spearman correlation** only.
- Reported field name: `proteingym_spearman`.
- Aggregation: arithmetic mean across the fixed evaluation assay set.

## Fixed Compute Budget

- Maximum budget per submission: **24 wall-clock hours**.
- Hardware class: **1x NVIDIA A100 GPU**.
- Budget includes:
  - model initialization,
  - data loading/preprocessing,
  - training,
  - checkpointing.
- Evaluation may be run after training, but ranking uses the checkpoint produced
  within the 24h training budget.

## Eligibility Gates (non-scoring)

Submissions are leaderboard-eligible only if all gates pass:

1. `budget_24h_a100`:
   - run metadata shows <= 24.0 training hours on one A100.
2. `reproducibility`:
   - seed/config snapshot is present and rerun variance stays within tolerance.
3. `checkpoint_integrity`:
   - checkpoint and scorecard load without manual patching.
4. `evaluation_integrity`:
   - scorecard contains required fields and fixed assay list.
5. `sanity_thresholds`:
   - no degenerate model behavior (NaN metrics, empty outputs, or failed eval).

If any gate fails, the submission is marked ineligible and not ranked.

## Required Artifacts

Each submission must include:

- `scorecard.json`
- `metrics.json`
- `hardware.json`
- `config_snapshot.yaml`
- `report.md`

Minimum required scorecard fields:

- `proteingym_spearman`
- `eligibility_gates`
- `runtime_hours`
- `hardware_fingerprint`
- `git_commit`
- `seed`

## Fixed Eval Protocol

- Use the canonical evaluator: `scripts/eval_profam.py`.
- Use the project-defined ProteinGym assay list (no custom assay subsets).
- Use deterministic seeds from the run config.
# Nanoprofam Leaderboard Contract

This document defines the official competition contract for `nanoprofam`.

## Ranking Metric (single metric only)

- The leaderboard is ranked by **ProteinGym Spearman correlation** only.
- Reported field name: `proteingym_spearman`.
- Aggregation: arithmetic mean across the fixed evaluation assay set.

## Fixed Compute Budget

- Maximum budget per submission: **24 wall-clock hours**.
- Hardware class: **1x NVIDIA A100 GPU**.
- Budget includes:
  - model initialization,
  - data loading/preprocessing,
  - training,
  - checkpointing.
- Evaluation may be run after training, but ranking uses the checkpoint produced
  within the 24h training budget.

## Eligibility Gates (non-scoring)

Submissions are leaderboard-eligible only if all gates pass:

1. `budget_24h_a100`:
   - run metadata shows <= 24.0 training hours on one A100.
2. `reproducibility`:
   - seed/config snapshot is present and rerun variance stays within tolerance.
3. `checkpoint_integrity`:
   - checkpoint and scorecard load without manual patching.
4. `evaluation_integrity`:
   - scorecard contains required fields and fixed assay list.
5. `sanity_thresholds`:
   - no degenerate model behavior (NaN metrics, empty outputs, or failed eval).

If any gate fails, the submission is marked ineligible and not ranked.

## Required Artifacts

Each submission must include:

- `scorecard.json`
- `metrics.json`
- `hardware.json`
- `config_snapshot.yaml`
- `report.md`

Minimum required scorecard fields:

- `proteingym_spearman`
- `eligibility_gates`
- `runtime_hours`
- `hardware_fingerprint`
- `git_commit`
- `seed`

## Fixed Eval Protocol

- Use the canonical evaluator: `scripts/eval_profam.py`.
- Use the project-defined ProteinGym assay list (no custom assay subsets).
- Use deterministic seeds from the run config.

## Tie-breakers

If `proteingym_spearman` ties:

1. lower `runtime_hours` wins,
2. then earlier submission time,
3. then lower model parameter count.

## Submission Table Fields

- Model tag
- `proteingym_spearman`
- Runtime hours
- Params
- Commit hash
- Run script/preset
- Eligibility status

