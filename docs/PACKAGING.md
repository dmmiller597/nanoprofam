# Nanoprofam Packaging Notes

This repository is being hardened toward standalone `nanoprofam` identity while
preserving compatibility with existing ProFam modules.

## Nanoprofam-native entrypoints

- Training: `scripts/train_nanoprofam.py`
- Evaluation + scorecards: `scripts/eval_profam.py`
- Canonical benchmark: `runs/protein_speedrun_24h.sh`

## Target-path policy

Use `src.nanoprofam.*` targets in Hydra configs for:

- data builders/datamodule/tokenizer,
- model wrappers,
- callbacks/trainer/logger wrappers.

Legacy `src.*` target names are maintained only for compatibility.

## Dependency and lockfile policy

- Use `uv` for environment management.
- Keep dependency declarations and tool config in `pyproject.toml`.
- Commit `uv.lock` when producing release snapshots or pinned benchmark tracks.

## Standalone extraction checklist

1. Replace remaining direct `src.*` imports under `src/nanoprofam/` with internal modules.
2. Remove compatibility wrappers no longer needed.
3. Finalize package metadata (`name=nanoprofam`) and CLI entrypoints.
4. Publish canonical benchmark docs (`docs/LEADERBOARD.md`, `docs/SPEEDRUN_24H.md`).
