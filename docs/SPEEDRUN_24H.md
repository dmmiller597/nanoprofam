# Canonical 24h Speedrun

Use `runs/protein_speedrun_24h.sh` as the canonical end-to-end benchmark path.

## Contract

- Train budget: <= 24 wall-clock hours
- Hardware class: 1x NVIDIA A100
- Ranking metric: `proteingym_spearman`
- Eligibility gates: budget, reproducibility, checkpoint integrity, eval integrity, sanity

## Usage

```bash
NANO_PROFAM_DATA_DIR=/path/to/ProFam-atlas \
bash runs/protein_speedrun_24h.sh
```

Optional overrides are forwarded to Hydra:

```bash
bash runs/protein_speedrun_24h.sh trainer.max_steps=10000
```

## Artifacts

The script writes:

- `<run_dir>/training_runtime.json`
- `<run_dir>/leaderboard/metrics.json`
- `<run_dir>/leaderboard/hardware.json`
- `<run_dir>/leaderboard/config_snapshot.yaml`
- `<run_dir>/leaderboard/scorecard.json`
- `<run_dir>/leaderboard/report.md`
- `<run_dir>/leaderboard_submission.tar.gz`
# Canonical 24h Speedrun

Use `runs/protein_speedrun_24h.sh` as the canonical end-to-end benchmark path.

## Contract

- Train budget: <= 24 wall-clock hours
- Hardware class: 1x NVIDIA A100
- Ranking metric: `proteingym_spearman`
- Eligibility gates: budget, reproducibility, checkpoint integrity, eval integrity, sanity

## Usage

```bash
NANO_PROFAM_DATA_DIR=/path/to/ProFam-atlas \
bash runs/protein_speedrun_24h.sh
```

Optional overrides are forwarded to Hydra:

```bash
bash runs/protein_speedrun_24h.sh trainer.max_steps=10000 logger=null
```

## Artifacts

The script writes:

- `<run_dir>/training_runtime.json`
- `<run_dir>/leaderboard/metrics.json`
- `<run_dir>/leaderboard/hardware.json`
- `<run_dir>/leaderboard/config_snapshot.yaml`
- `<run_dir>/leaderboard/scorecard.json`
- `<run_dir>/leaderboard/report.md`
- `<run_dir>/leaderboard_submission.tar.gz`
