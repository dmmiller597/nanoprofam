import argparse
import json
import math
import os
import time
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


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device)
        else:
            out[key] = value
    return out


@torch.no_grad()
def _evaluate_per_residue_metrics(model, datamodule, device: torch.device, max_batches: int):
    results = {}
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
            "batches_evaluated": batch_count if max_batches <= 0 else min(batch_count, max_batches),
        }
    return results


@torch.no_grad()
def _evaluate_proteingym_and_scoring_throughput(
    model, datamodule, device: torch.device, max_batches: int
):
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

    spearmans = []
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
            L = batch["completion_ids"].shape[-1]
            L_prompt = batch["input_ids"].shape[-1]
            scoring_batch_size = (
                max(model.scoring_max_tokens // (L + L_prompt), 1) if use_cache else 1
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


def main():
    parser = argparse.ArgumentParser(description="Unified nanoprofam evaluation")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        required=True,
        help="Path to run directory containing .hydra/config.yaml and checkpoints/last.ckpt",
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
    args = parser.parse_args()

    checkpoint_dir = os.path.abspath(args.checkpoint_dir)
    model = load_checkpoint(checkpoint_dir)
    model.eval()
    device = torch.device(args.device)
    model.to(device)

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

    report = {
        "checkpoint_dir": checkpoint_dir,
        "device": str(device),
        "per_residue_metrics": per_residue,
        **gym_and_speed,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

