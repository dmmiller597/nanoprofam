import argparse
import csv
import json
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


def _safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Append leaderboard artifacts into a scaling CSV row"
    )
    parser.add_argument("--scorecard", type=str, required=True)
    parser.add_argument("--metrics", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-csv", type=str, required=True)
    parser.add_argument("--run-tag", type=str, default="run")
    args = parser.parse_args()

    scorecard = _load_json(Path(args.scorecard))
    metrics = _load_json(Path(args.metrics))
    cfg = OmegaConf.load(args.config)

    per_residue = metrics.get("per_residue_metrics", {})
    nlls = []
    ppls = []
    tokens_eval = 0
    for payload in per_residue.values():
        nll = payload.get("per_residue_nll")
        ppl = payload.get("per_residue_perplexity")
        if isinstance(nll, (int, float)):
            nlls.append(float(nll))
        if isinstance(ppl, (int, float)):
            ppls.append(float(ppl))
        tokens_eval += int(payload.get("tokens_evaluated", 0) or 0)

    scoring = metrics.get("scoring_throughput", {})
    with_cache = (scoring.get("with_kv_cache") or {}).get("variants_per_sec")
    without_cache = (scoring.get("without_kv_cache") or {}).get("variants_per_sec")

    row = {
        "run_tag": args.run_tag,
        "checkpoint_dir": scorecard.get("checkpoint_dir"),
        "num_parameters": scorecard.get("num_parameters"),
        "trained_tokens_target": scorecard.get("trained_tokens_target"),
        "tokens_evaluated_total": tokens_eval,
        "runtime_hours": scorecard.get("runtime_hours"),
        "with_cache_variants_per_sec": with_cache,
        "without_cache_variants_per_sec": without_cache,
        "mean_per_residue_nll": _safe_mean(nlls),
        "mean_per_residue_perplexity": _safe_mean(ppls),
        "proteingym_spearman": scorecard.get("proteingym_spearman"),
        "eligibility": scorecard.get("eligibility"),
        "model_hidden_size": cfg.model.config.hidden_size,
        "model_layers": cfg.model.config.num_hidden_layers,
        "model_heads": cfg.model.config.num_attention_heads,
    }

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    write_header = not output_path.exists()
    with output_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(
        json.dumps(
            {
                "output_csv": str(output_path),
                "run_tag": args.run_tag,
                "proteingym_spearman": row["proteingym_spearman"],
                "eligibility": row["eligibility"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
