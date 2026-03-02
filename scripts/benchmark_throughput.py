import argparse
import json
import time

import hydra
import rootutils
import torch
from hydra import compose, initialize

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


def _build_model(compile_model: bool, optimizer: str, fp8_recipe: str):
    with initialize(config_path="../configs", version_base="1.3"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[
                "experiment=train_nanoprofam_example",
                f"model.compile_model={'true' if compile_model else 'false'}",
                f"model.optimizer={optimizer}",
                f"model.fp8_recipe={fp8_recipe}",
                "model.config.hidden_size=64",
                "model.config.intermediate_size=128",
                "model.config.num_attention_heads=4",
                "model.config.num_hidden_layers=1",
                "model.config.num_key_value_heads=4",
                "model.config.max_position_embeddings=1024",
                "model.config.scoring_max_tokens=10240",
                "model.config.attn_implementation=null",
            ],
        )
    tokenizer = hydra.utils.instantiate(cfg.tokenizer)
    model = hydra.utils.instantiate(cfg.model, tokenizer=tokenizer)
    return model, tokenizer


def _synthetic_batch(tokenizer, batch_size: int, seq_len: int, device: torch.device):
    bos = tokenizer.bos_token_id
    sep = tokenizer.sep_token_id
    aa = tokenizer.convert_tokens_to_ids("A")
    row = [bos] + [aa] * (seq_len - 2) + [sep]
    ids = torch.tensor([row] * batch_size, device=device, dtype=torch.long)
    attn = torch.ones_like(ids, device=device, dtype=torch.long)
    labels = ids.clone()
    return ids, attn, labels


def _synthetic_scoring_batch(
    tokenizer,
    num_variants: int,
    prompt_len: int,
    completion_len: int,
    device: torch.device,
):
    bos = tokenizer.bos_token_id
    sep = tokenizer.sep_token_id
    aa = tokenizer.convert_tokens_to_ids("A")
    doc_tok = tokenizer.convert_tokens_to_ids("[RAW]")
    if doc_tok is None or doc_tok < 0:
        doc_tok = bos + 1

    prompt_len = max(prompt_len, 5)
    completion_len = max(completion_len, 4)

    prompt = [bos, doc_tok] + [aa] * (prompt_len - 2)
    completion = [sep] + [aa] * (completion_len - 2) + [sep]

    input_ids = torch.tensor([prompt], device=device, dtype=torch.long)
    completion_ids = torch.tensor(
        [[completion] * num_variants], device=device, dtype=torch.long
    )
    return input_ids, completion_ids


@torch.no_grad()
def _benchmark_scoring(
    model,
    tokenizer,
    device: torch.device,
    num_variants: int,
    prompt_len: int,
    completion_len: int,
    scoring_repeats: int,
):
    input_ids, completion_ids = _synthetic_scoring_batch(
        tokenizer=tokenizer,
        num_variants=num_variants,
        prompt_len=prompt_len,
        completion_len=completion_len,
        device=device,
    )
    results = {}
    for use_cache in (True, False):
        scoring_batch_size = (
            max(model.scoring_max_tokens // (prompt_len + completion_len), 1)
            if use_cache
            else 1
        )
        model.score_seqs(
            input_ids=input_ids,
            completion_ids=completion_ids,
            use_cache=use_cache,
            batch_size=scoring_batch_size,
        )
        start = time.perf_counter()
        for _ in range(scoring_repeats):
            model.score_seqs(
                input_ids=input_ids,
                completion_ids=completion_ids,
                use_cache=use_cache,
                batch_size=scoring_batch_size,
            )
        elapsed = time.perf_counter() - start
        total_variants = num_variants * scoring_repeats
        results["with_kv_cache" if use_cache else "without_kv_cache"] = {
            "variants_scored": total_variants,
            "elapsed_sec": elapsed,
            "variants_per_sec": total_variants / max(elapsed, 1e-9),
            "scoring_batch_size": scoring_batch_size,
        }
    return results


def run_benchmark(
    device: str = "cpu",
    batch_size: int = 2,
    seq_len: int = 256,
    steps: int = 20,
    compile_model: bool = False,
    optimizer_name: str = "adamw",
    fp8_recipe: str = "off",
    scoring_variants: int = 128,
    scoring_prompt_len: int = 128,
    scoring_completion_len: int = 96,
    scoring_repeats: int = 3,
):
    torch_device = torch.device(device)
    model, tokenizer = _build_model(
        compile_model=compile_model, optimizer=optimizer_name, fp8_recipe=fp8_recipe
    )
    model.to(torch_device)
    model.train()
    model.setup("fit")

    optim_dict = model.configure_optimizers()
    optimizer = optim_dict["optimizer"]

    input_ids, attention_mask, labels = _synthetic_batch(
        tokenizer, batch_size=batch_size, seq_len=seq_len, device=torch_device
    )

    # warmup
    for _ in range(3):
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        out.loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    start = time.perf_counter()
    for _ in range(steps):
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        out.loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    elapsed = time.perf_counter() - start

    total_tokens = steps * batch_size * seq_len
    tokens_per_sec = total_tokens / max(elapsed, 1e-9)
    model.eval()
    scoring_throughput = _benchmark_scoring(
        model=model,
        tokenizer=tokenizer,
        device=torch_device,
        num_variants=scoring_variants,
        prompt_len=scoring_prompt_len,
        completion_len=scoring_completion_len,
        scoring_repeats=scoring_repeats,
    )
    return {
        "device": str(torch_device),
        "compile_model": compile_model,
        "optimizer": optimizer.__class__.__name__,
        "requested_optimizer": optimizer_name,
        "fp8_recipe": fp8_recipe,
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "elapsed_sec": elapsed,
        "tokens_per_sec": tokens_per_sec,
        "scoring_throughput": scoring_throughput,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Nanoprofam training-step throughput benchmark"
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--compile-model", action="store_true", default=False)
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=["adamw", "muon_adamw"],
    )
    parser.add_argument(
        "--fp8-recipe",
        type=str,
        default="off",
        choices=["off", "tensorwise"],
    )
    parser.add_argument("--scoring-variants", type=int, default=128)
    parser.add_argument("--scoring-prompt-len", type=int, default=128)
    parser.add_argument("--scoring-completion-len", type=int, default=96)
    parser.add_argument("--scoring-repeats", type=int, default=3)
    args = parser.parse_args()

    results = run_benchmark(
        device=args.device,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        steps=args.steps,
        compile_model=args.compile_model,
        optimizer_name=args.optimizer,
        fp8_recipe=args.fp8_recipe,
        scoring_variants=args.scoring_variants,
        scoring_prompt_len=args.scoring_prompt_len,
        scoring_completion_len=args.scoring_completion_len,
        scoring_repeats=args.scoring_repeats,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

