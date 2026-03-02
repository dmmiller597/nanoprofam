import argparse
import json
from pathlib import Path

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from scripts.benchmark_throughput import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run compile/fp8/muon/cache performance matrix"
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--output-json", type=str, default="logs/perf/perf_matrix.json")
    parser.add_argument("--scoring-variants", type=int, default=96)
    parser.add_argument("--scoring-repeats", type=int, default=2)
    args = parser.parse_args()

    combos = []
    for compile_model in (False, True):
        for optimizer in ("adamw", "muon_adamw"):
            for fp8_recipe in ("off", "tensorwise"):
                combos.append(
                    {
                        "compile_model": compile_model,
                        "optimizer": optimizer,
                        "fp8_recipe": fp8_recipe,
                    }
                )

    rows = []
    for combo in combos:
        result = run_benchmark(
            device=args.device,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            steps=args.steps,
            compile_model=combo["compile_model"],
            optimizer_name=combo["optimizer"],
            fp8_recipe=combo["fp8_recipe"],
            scoring_variants=args.scoring_variants,
            scoring_repeats=args.scoring_repeats,
        )
        rows.append(result)

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "nanoprofam.perf_matrix.v1",
        "device": args.device,
        "rows": rows,
    }
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_json": str(output_path), "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
