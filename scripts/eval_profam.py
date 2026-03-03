import argparse
import datetime as dt
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import rootutils
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from scipy.stats import spearmanr

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.models.base import load_checkpoint
from src.nanoprofam.report import generate, log_section, reset


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return out


def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def _json_ready(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_json_ready(v) for v in obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def _read_runtime_hours(checkpoint_dir: Path) -> float | None:
    runtime_path = checkpoint_dir / "training_runtime.json"
    if not runtime_path.exists():
        return None
    try:
        payload = json.loads(runtime_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return _safe_float(payload.get("runtime_hours"))


def _git_commit_hash() -> str | None:
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return output or None
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def _collect_hardware(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "gpu_total_memory_gb": None,
        "gpu_compute_capability": None,
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "is_a100": False,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else 0
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["gpu_total_memory_gb"] = round(props.total_memory / (1024**3), 2)
        info["gpu_compute_capability"] = f"{props.major}.{props.minor}"
        info["is_a100"] = "A100" in props.name.upper() or "A40" in props.name.upper()

    fingerprint_fields = [
        str(info["device"]),
        str(info["gpu_name"]),
        str(info["gpu_total_memory_gb"]),
        str(info["gpu_compute_capability"]),
        str(info["torch_version"]),
        str(info["cuda_runtime_version"]),
    ]
    info["fingerprint"] = "|".join(fingerprint_fields)
    return info


@torch.no_grad()
def _evaluate_per_residue_metrics(
    model: Any,
    datamodule: Any,
    device: torch.device,
    max_batches: int,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    val_loaders = datamodule.val_dataloader()
    for loader, ds_name in zip(val_loaders, datamodule.val_dataset_names):
        if ds_name == "proteingym":
            continue

        total_nll = 0.0
        total_tokens = 0
        batch_count = 0
        for batch in loader:
            batch_count += 1
            if max_batches > 0 and batch_count > max_batches:
                break
            batch = _to_device(batch, device)

            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            ).logits
            labels = batch["labels"].clone()
            labels[labels == model.tokenizer.bos_token_id] = -100
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            nll_sum = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="sum",
            )
            token_count = int((shift_labels != -100).sum().item())
            total_nll += float(nll_sum.item())
            total_tokens += token_count

        if total_tokens == 0:
            per_residue_nll = float("inf")
            perplexity = float("inf")
        else:
            per_residue_nll = total_nll / total_tokens
            perplexity = float(math.exp(per_residue_nll))
        results[ds_name] = {
            "per_residue_nll": per_residue_nll,
            "per_residue_perplexity": perplexity,
            "tokens_evaluated": total_tokens,
            "batches_evaluated": (
                batch_count if max_batches <= 0 else min(batch_count, max_batches)
            ),
        }
    return results


@torch.no_grad()
def _evaluate_proteingym_and_scoring_throughput(
    model: Any,
    datamodule: Any,
    device: torch.device,
    max_batches: int,
) -> dict[str, Any]:
    val_loaders = datamodule.val_dataloader()
    proteingym_loader = None
    for loader, ds_name in zip(val_loaders, datamodule.val_dataset_names):
        if ds_name == "proteingym":
            proteingym_loader = loader
            break
    if proteingym_loader is None:
        return {
            "proteingym": {"available": False},
            "scoring_throughput": {"available": False},
        }

    spearmans: list[float] = []
    throughput_results: dict[str, dict[str, float | int]] = {}
    for use_cache in (True, False):
        total_variants = 0
        total_sec = 0.0
        batch_count = 0
        for batch in proteingym_loader:
            batch_count += 1
            if max_batches > 0 and batch_count > max_batches:
                break
            batch = _to_device(batch, device)
            completion_len = batch["completion_ids"].shape[-1]
            prompt_len = batch["input_ids"].shape[-1]
            scoring_batch_size = (
                max(model.scoring_max_tokens // (completion_len + prompt_len), 1)
                if use_cache
                else 1
            )

            t0 = time.perf_counter()
            lls = model.score_seqs(
                batch["input_ids"],
                batch["completion_ids"],
                use_cache=use_cache,
                batch_size=scoring_batch_size,
            )
            total_sec += time.perf_counter() - t0
            total_variants += int(batch["completion_ids"].shape[1])

            if use_cache:
                dms = batch["DMS_scores"][0].to(torch.float32).cpu().numpy()
                if lls.min() == lls.max():
                    spearman = 0.0
                else:
                    spearman, _ = spearmanr(lls.astype(np.float32), dms)
                    if np.isnan(spearman):
                        spearman = 0.0
                spearmans.append(float(spearman))

        variants_per_sec = total_variants / max(total_sec, 1e-9)
        throughput_results["with_kv_cache" if use_cache else "without_kv_cache"] = {
            "variants_scored": total_variants,
            "elapsed_sec": total_sec,
            "variants_per_sec": variants_per_sec,
        }

    mean_spearman = float(np.mean(spearmans)) if spearmans else 0.0
    return {
        "proteingym": {
            "available": True,
            "mean_spearman": mean_spearman,
            "batches_evaluated": len(spearmans),
        },
        "scoring_throughput": {"available": True, **throughput_results},
    }


def _build_eligibility_gates(
    *,
    runtime_hours: float | None,
    max_runtime_hours: float,
    require_a100: bool,
    hardware: dict[str, Any],
    cfg: Any,
    checkpoint_ok: bool,
    proteingym_spearman: float | None,
    per_residue_metrics: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    gates: dict[str, dict[str, Any]] = {}

    if runtime_hours is None:
        budget_pass = False
        budget_reason = "runtime_hours missing"
    else:
        budget_pass = runtime_hours <= max_runtime_hours
        budget_reason = (
            f"runtime_hours={runtime_hours:.4f} within <= {max_runtime_hours:.2f}"
            if budget_pass
            else f"runtime_hours={runtime_hours:.4f} exceeds {max_runtime_hours:.2f}"
        )
    if require_a100:
        if hardware.get("is_a100"):
            budget_reason = f"{budget_reason}; A100/A40 check passed"
        else:
            budget_pass = False
            budget_reason = f"{budget_reason}; A100/A40 check failed"
    gates["budget_24h_a100"] = {"pass": budget_pass, "reason": budget_reason}

    seed = cfg.get("seed", None)
    gates["reproducibility"] = {
        "pass": seed is not None,
        "reason": f"seed={seed}" if seed is not None else "seed missing in config",
    }
    gates["checkpoint_integrity"] = {
        "pass": checkpoint_ok,
        "reason": "checkpoint loaded successfully"
        if checkpoint_ok
        else "checkpoint failed to load",
    }
    gates["evaluation_integrity"] = {
        "pass": proteingym_spearman is not None,
        "reason": "ProteinGym Spearman computed"
        if proteingym_spearman is not None
        else "ProteinGym Spearman missing/invalid",
    }

    sanity_pass = True
    for metric_payload in per_residue_metrics.values():
        nll = _safe_float(metric_payload.get("per_residue_nll"))
        ppl = _safe_float(metric_payload.get("per_residue_perplexity"))
        if nll is None or ppl is None:
            sanity_pass = False
            break
    gates["sanity_thresholds"] = {
        "pass": sanity_pass,
        "reason": "residue metrics finite"
        if sanity_pass
        else "found non-finite residue metrics",
    }
    return gates


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified protein benchmark scorecard emitter"
    )
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-val-batches", type=int, default=50)
    parser.add_argument("--runtime-hours", type=float, default=None)
    parser.add_argument("--max-runtime-hours", type=float, default=24.0)
    parser.add_argument("--require-a100", action="store_true", default=False)
    parser.add_argument("--skip-report", action="store_true", default=False)
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir).resolve()
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (checkpoint_dir / "leaderboard")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_ok = False
    model = load_checkpoint(str(checkpoint_dir))
    checkpoint_ok = True
    model.eval()
    device = torch.device(args.device)
    model.to(device)
    num_parameters = int(sum(p.numel() for p in model.parameters()))

    cfg = OmegaConf.load(os.path.join(checkpoint_dir, ".hydra", "config.yaml"))
    datamodule = hydra.utils.instantiate(
        cfg.data,
        tokenizer=model.tokenizer,
        _convert_="partial",
    )
    datamodule.setup("fit")

    per_residue = _evaluate_per_residue_metrics(
        model=model,
        datamodule=datamodule,
        device=device,
        max_batches=args.max_val_batches,
    )
    gym_and_speed = _evaluate_proteingym_and_scoring_throughput(
        model=model,
        datamodule=datamodule,
        device=device,
        max_batches=args.max_val_batches,
    )

    runtime_hours = (
        args.runtime_hours
        if args.runtime_hours is not None
        else _read_runtime_hours(checkpoint_dir)
    )
    hardware = _collect_hardware(device)
    proteingym_spearman = _safe_float(gym_and_speed["proteingym"].get("mean_spearman"))
    gates = _build_eligibility_gates(
        runtime_hours=runtime_hours,
        max_runtime_hours=args.max_runtime_hours,
        require_a100=args.require_a100,
        hardware=hardware,
        cfg=cfg,
        checkpoint_ok=checkpoint_ok,
        proteingym_spearman=proteingym_spearman,
        per_residue_metrics=per_residue,
    )
    eligible = all(gate["pass"] for gate in gates.values())

    metrics = _json_ready(
        {
            "schema_version": "nanoprofam.metrics.v1",
            "checkpoint_dir": str(checkpoint_dir),
            "device": str(device),
            "max_val_batches": args.max_val_batches,
            "per_residue_metrics": per_residue,
            **gym_and_speed,
            "num_parameters": num_parameters,
        }
    )

    scorecard = _json_ready(
        {
            "schema_version": "nanoprofam.scorecard.v1",
            "generated_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ranking_metric": "proteingym_spearman",
            "proteingym_spearman": proteingym_spearman,
            "eligibility": eligible,
            "eligibility_gates": gates,
            "runtime_hours": runtime_hours,
            "hardware_fingerprint": hardware["fingerprint"],
            "git_commit": _git_commit_hash(),
            "seed": cfg.get("seed", None),
            "assay_set": list(cfg.constants.get("gym_val_assay_list", [])),
            "checkpoint_dir": str(checkpoint_dir),
            "num_parameters": num_parameters,
        }
    )
    hardware = _json_ready(hardware)

    metrics_path = output_dir / "metrics.json"
    hardware_path = output_dir / "hardware.json"
    scorecard_path = output_dir / "scorecard.json"
    config_snapshot_path = output_dir / "config_snapshot.yaml"

    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    hardware_path.write_text(json.dumps(hardware, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    scorecard_path.write_text(json.dumps(scorecard, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    config_snapshot_path.write_text(OmegaConf.to_yaml(cfg), encoding="utf-8")

    report_path = None
    if not args.skip_report:
        reset()
        log_section("Leaderboard Scorecard", scorecard)
        log_section("Metric Summary", metrics)
        report_path = generate(
            str(output_dir / "report.md"),
            artifact_paths={
                "scorecard": str(scorecard_path),
                "metrics": str(metrics_path),
                "hardware": str(hardware_path),
                "config_snapshot": str(config_snapshot_path),
            },
            runtime_hours=runtime_hours,
            hardware_fingerprint=hardware.get("fingerprint"),
            metadata={
                "checkpoint_dir": str(checkpoint_dir),
                "git_commit": scorecard["git_commit"],
                "seed": scorecard["seed"],
            },
        )

    output_payload = {
        "output_dir": str(output_dir),
        "scorecard_path": str(scorecard_path),
        "metrics_path": str(metrics_path),
        "hardware_path": str(hardware_path),
        "config_snapshot_path": str(config_snapshot_path),
        "report_path": report_path,
        "scorecard": scorecard,
    }
    print(json.dumps(output_payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
import argparse
import datetime as dt
import importlib.util
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import rootutils
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from scipy.stats import spearmanr

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.nanoprofam.models.base import load_checkpoint
from src.nanoprofam.report import generate, log_section, reset


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return out


def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def _json_ready(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_ready(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_ready(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_json_ready(v) for v in obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def _read_runtime_hours(checkpoint_dir: Path) -> float | None:
    runtime_path = checkpoint_dir / "training_runtime.json"
    if not runtime_path.exists():
        return None
    try:
        payload = json.loads(runtime_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return _safe_float(payload.get("runtime_hours"))


def _git_commit_hash() -> str | None:
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return output or None
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def _collect_hardware(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "gpu_total_memory_gb": None,
        "gpu_compute_capability": None,
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "is_a100": False,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else 0
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["gpu_total_memory_gb"] = round(props.total_memory / (1024**3), 2)
        info["gpu_compute_capability"] = f"{props.major}.{props.minor}"
        info["is_a100"] = "A100" in props.name.upper() or "A40" in props.name.upper()

    fingerprint_fields = [
        str(info["device"]),
        str(info["gpu_name"]),
        str(info["gpu_total_memory_gb"]),
        str(info["gpu_compute_capability"]),
        str(info["torch_version"]),
        str(info["cuda_runtime_version"]),
    ]
    info["fingerprint"] = "|".join(fingerprint_fields)
    return info


@torch.no_grad()
def _evaluate_per_residue_metrics(
    model: Any,
    datamodule: Any,
    device: torch.device,
    max_batches: int,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    val_loaders = datamodule.val_dataloader()
    for loader, ds_name in zip(val_loaders, datamodule.val_dataset_names):
        if ds_name == "proteingym":
            continue

        total_nll = 0.0
        total_tokens = 0
        batch_count = 0
        for batch in loader:
            batch_count += 1
            if max_batches > 0 and batch_count > max_batches:
                break
            batch = _to_device(batch, device)

            logits = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            ).logits
            labels = batch["labels"].clone()
            labels[labels == model.tokenizer.bos_token_id] = -100
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            nll_sum = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="sum",
            )
            token_count = int((shift_labels != -100).sum().item())
            total_nll += float(nll_sum.item())
            total_tokens += token_count

        if total_tokens == 0:
            per_residue_nll = float("inf")
            perplexity = float("inf")
        else:
            per_residue_nll = total_nll / total_tokens
            perplexity = float(math.exp(per_residue_nll))
        results[ds_name] = {
            "per_residue_nll": per_residue_nll,
            "per_residue_perplexity": perplexity,
            "tokens_evaluated": total_tokens,
            "batches_evaluated": (
                batch_count if max_batches <= 0 else min(batch_count, max_batches)
            ),
        }
    return results


@torch.no_grad()
def _evaluate_proteingym_and_scoring_throughput(
    model: Any,
    datamodule: Any,
    device: torch.device,
    max_batches: int,
) -> dict[str, Any]:
    val_loaders = datamodule.val_dataloader()
    proteingym_loader = None
    for loader, ds_name in zip(val_loaders, datamodule.val_dataset_names):
        if ds_name == "proteingym":
            proteingym_loader = loader
            break
    if proteingym_loader is None:
        return {
            "proteingym": {"available": False},
            "scoring_throughput": {"available": False},
        }

    spearmans: list[float] = []
    throughput_results: dict[str, dict[str, float | int]] = {}
    for use_cache in (True, False):
        total_variants = 0
        total_sec = 0.0
        batch_count = 0
        for batch in proteingym_loader:
            batch_count += 1
            if max_batches > 0 and batch_count > max_batches:
                break
            batch = _to_device(batch, device)
            completion_len = batch["completion_ids"].shape[-1]
            prompt_len = batch["input_ids"].shape[-1]
            scoring_batch_size = (
                max(model.scoring_max_tokens // (completion_len + prompt_len), 1)
                if use_cache
                else 1
            )

            t0 = time.perf_counter()
            lls = model.score_seqs(
                batch["input_ids"],
                batch["completion_ids"],
                use_cache=use_cache,
                batch_size=scoring_batch_size,
            )
            total_sec += time.perf_counter() - t0
            total_variants += int(batch["completion_ids"].shape[1])

            if use_cache:
                dms = batch["DMS_scores"][0].to(torch.float32).cpu().numpy()
                if lls.min() == lls.max():
                    spearman = 0.0
                else:
                    spearman, _ = spearmanr(lls.astype(np.float32), dms)
                    if np.isnan(spearman):
                        spearman = 0.0
                spearmans.append(float(spearman))

        variants_per_sec = total_variants / max(total_sec, 1e-9)
        throughput_results["with_kv_cache" if use_cache else "without_kv_cache"] = {
            "variants_scored": total_variants,
            "elapsed_sec": total_sec,
            "variants_per_sec": variants_per_sec,
        }

    mean_spearman = float(np.mean(spearmans)) if spearmans else 0.0
    return {
        "proteingym": {
            "available": True,
            "mean_spearman": mean_spearman,
            "batches_evaluated": len(spearmans),
        },
        "scoring_throughput": {"available": True, **throughput_results},
    }


def _evaluate_sequence_quality_proxies(
    prompt_fasta: str | None,
    generated_fasta: str | None,
) -> dict[str, Any]:
    if not prompt_fasta or not generated_fasta:
        return {
            "available": False,
            "reason": "prompt/generated fasta not provided",
        }

    try:
        from src.utils.evaluation_utils import sequence_only_evaluation
    except Exception as exc:
        return {"available": False, "reason": f"failed import: {exc}"}

    try:
        result = sequence_only_evaluation(prompt_fasta, generated_fasta)
        return {"available": True, **result}
    except Exception as exc:  # pragma: no cover - optional pathway
        return {"available": False, "reason": f"evaluation failed: {exc}"}


def _advanced_evaluator_status() -> dict[str, Any]:
    return {
        "hmmer": {
            "available_dependency": importlib.util.find_spec("pyhmmer") is not None,
            "enabled_in_public_eval": False,
            "stage": "final_private",
        },
        "esmfold": {
            "available_dependency": importlib.util.find_spec("transformers") is not None,
            "enabled_in_public_eval": False,
            "stage": "final_private",
        },
    }


def _build_eligibility_gates(
    *,
    runtime_hours: float | None,
    max_runtime_hours: float,
    require_a100: bool,
    hardware: dict[str, Any],
    cfg: Any,
    checkpoint_ok: bool,
    proteingym_spearman: float | None,
    per_residue_metrics: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    gates: dict[str, dict[str, Any]] = {}

    if runtime_hours is None:
        budget_pass = False
        budget_reason = "runtime_hours missing"
    else:
        budget_pass = runtime_hours <= max_runtime_hours
        budget_reason = (
            f"runtime_hours={runtime_hours:.4f} within <= {max_runtime_hours:.2f}"
            if budget_pass
            else f"runtime_hours={runtime_hours:.4f} exceeds {max_runtime_hours:.2f}"
        )
    if require_a100:
        if hardware.get("is_a100"):
            budget_reason = f"{budget_reason}; A100/A40 check passed"
        else:
            budget_pass = False
            budget_reason = f"{budget_reason}; A100/A40 check failed"
    gates["budget_24h_a100"] = {"pass": budget_pass, "reason": budget_reason}

    seed = cfg.get("seed", None)
    repro_pass = seed is not None
    gates["reproducibility"] = {
        "pass": repro_pass,
        "reason": f"seed={seed}" if repro_pass else "seed missing in config",
    }

    gates["checkpoint_integrity"] = {
        "pass": checkpoint_ok,
        "reason": "checkpoint loaded successfully"
        if checkpoint_ok
        else "checkpoint failed to load",
    }

    eval_pass = proteingym_spearman is not None
    gates["evaluation_integrity"] = {
        "pass": eval_pass,
        "reason": "ProteinGym Spearman computed"
        if eval_pass
        else "ProteinGym Spearman missing/invalid",
    }

    sanity_pass = True
    for metric_payload in per_residue_metrics.values():
        nll = _safe_float(metric_payload.get("per_residue_nll"))
        ppl = _safe_float(metric_payload.get("per_residue_perplexity"))
        if nll is None or ppl is None:
            sanity_pass = False
            break
    gates["sanity_thresholds"] = {
        "pass": sanity_pass,
        "reason": "residue metrics finite"
        if sanity_pass
        else "found non-finite residue metrics",
    }

    return gates


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified nanoprofam evaluation and scorecard emitter"
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        required=True,
        help="Run directory containing .hydra/config.yaml and checkpoints/last.ckpt",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write metrics.json/hardware.json/scorecard.json/report.md",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=50,
        help="Max batches per validation loader (-1 for all).",
    )
    parser.add_argument(
        "--runtime-hours",
        type=float,
        default=None,
        help="Training runtime hours (if omitted, tries checkpoint_dir/training_runtime.json).",
    )
    parser.add_argument(
        "--max-runtime-hours",
        type=float,
        default=24.0,
        help="Eligibility gate upper bound for runtime.",
    )
    parser.add_argument(
        "--require-a100",
        action="store_true",
        default=False,
        help="Enable eligibility gate requiring one A100 GPU.",
    )
    parser.add_argument(
        "--prompt-fasta",
        type=str,
        default=None,
        help="Optional prompt FASTA for sequence-quality proxy evaluation.",
    )
    parser.add_argument(
        "--generated-fasta",
        type=str,
        default=None,
        help="Optional generated FASTA for sequence-quality proxy evaluation.",
    )
    parser.add_argument(
        "--a100-hourly-cost-usd",
        type=float,
        default=None,
        help="Optional cost hint used in report markdown.",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        default=False,
        help="Skip report.md generation.",
    )
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir).resolve()
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (checkpoint_dir / "leaderboard")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_ok = False
    model = load_checkpoint(str(checkpoint_dir))
    checkpoint_ok = True
    model.eval()
    device = torch.device(args.device)
    model.to(device)
    num_parameters = int(sum(p.numel() for p in model.parameters()))

    cfg_path = checkpoint_dir / ".hydra" / "config.yaml"
    cfg = OmegaConf.load(str(cfg_path))
    datamodule = hydra.utils.instantiate(
        cfg.data,
        tokenizer=model.tokenizer,
        _convert_="partial",
    )
    datamodule.setup("fit")

    per_residue = _evaluate_per_residue_metrics(
        model=model,
        datamodule=datamodule,
        device=device,
        max_batches=args.max_val_batches,
    )
    gym_and_speed = _evaluate_proteingym_and_scoring_throughput(
        model=model,
        datamodule=datamodule,
        device=device,
        max_batches=args.max_val_batches,
    )
    sequence_quality = _evaluate_sequence_quality_proxies(
        prompt_fasta=args.prompt_fasta,
        generated_fasta=args.generated_fasta,
    )
    advanced_evaluators = _advanced_evaluator_status()
    hardware = _collect_hardware(device)

    runtime_hours = (
        args.runtime_hours
        if args.runtime_hours is not None
        else _read_runtime_hours(checkpoint_dir)
    )
    max_steps = cfg.trainer.get("max_steps", None)
    tokens_per_document = cfg.trainer.get("tokens_per_document", None)
    trained_tokens_target = None
    if isinstance(max_steps, int) and max_steps > 0 and tokens_per_document is not None:
        trained_tokens_target = int(max_steps * int(tokens_per_document))

    proteingym_spearman = _safe_float(gym_and_speed["proteingym"].get("mean_spearman"))
    gates = _build_eligibility_gates(
        runtime_hours=runtime_hours,
        max_runtime_hours=args.max_runtime_hours,
        require_a100=args.require_a100,
        hardware=hardware,
        cfg=cfg,
        checkpoint_ok=checkpoint_ok,
        proteingym_spearman=proteingym_spearman,
        per_residue_metrics=per_residue,
    )
    eligible = all(gate["pass"] for gate in gates.values())

    metrics = {
        "schema_version": "nanoprofam.metrics.v1",
        "checkpoint_dir": str(checkpoint_dir),
        "device": str(device),
        "max_val_batches": args.max_val_batches,
        "per_residue_metrics": per_residue,
        **gym_and_speed,
        "sequence_quality_proxies": sequence_quality,
        "advanced_evaluators": advanced_evaluators,
        "num_parameters": num_parameters,
        "trained_tokens_target": trained_tokens_target,
    }
    metrics = _json_ready(metrics)

    scorecard = {
        "schema_version": "nanoprofam.scorecard.v1",
        "generated_at_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ranking_metric": "proteingym_spearman",
        "proteingym_spearman": proteingym_spearman,
        "eligibility": eligible,
        "eligibility_gates": gates,
        "runtime_hours": runtime_hours,
        "hardware_fingerprint": hardware["fingerprint"],
        "git_commit": _git_commit_hash(),
        "seed": cfg.get("seed", None),
        "assay_set": list(cfg.constants.get("gym_val_assay_list", [])),
        "checkpoint_dir": str(checkpoint_dir),
        "num_parameters": num_parameters,
        "trained_tokens_target": trained_tokens_target,
    }
    scorecard = _json_ready(scorecard)
    hardware = _json_ready(hardware)

    metrics_path = output_dir / "metrics.json"
    hardware_path = output_dir / "hardware.json"
    scorecard_path = output_dir / "scorecard.json"
    config_snapshot_path = output_dir / "config_snapshot.yaml"

    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    hardware_path.write_text(
        json.dumps(hardware, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    scorecard_path.write_text(
        json.dumps(scorecard, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    config_snapshot_path.write_text(OmegaConf.to_yaml(cfg), encoding="utf-8")

    report_path = None
    if not args.skip_report:
        reset()
        log_section("Leaderboard Scorecard", scorecard)
        log_section("Metric Summary", metrics)
        report_path = generate(
            str(output_dir / "report.md"),
            artifact_paths={
                "scorecard": str(scorecard_path),
                "metrics": str(metrics_path),
                "hardware": str(hardware_path),
                "config_snapshot": str(config_snapshot_path),
            },
            runtime_hours=runtime_hours,
            hardware_fingerprint=hardware.get("fingerprint"),
            metadata={
                "checkpoint_dir": str(checkpoint_dir),
                "git_commit": scorecard["git_commit"],
                "seed": scorecard["seed"],
                "a100_hourly_cost_usd": args.a100_hourly_cost_usd,
            },
        )

    output_payload = {
        "output_dir": str(output_dir),
        "scorecard_path": str(scorecard_path),
        "metrics_path": str(metrics_path),
        "hardware_path": str(hardware_path),
        "config_snapshot_path": str(config_snapshot_path),
        "report_path": report_path,
        "scorecard": scorecard,
    }
    print(json.dumps(output_payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

