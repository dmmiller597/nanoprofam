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
                "experiment=train_profam_example",
                "model._target_=src.nanoprofam.models.llama.NanoProFamLlamaLitModule",
                f"+model.compile_model={'true' if compile_model else 'false'}",
                f"model.optimizer={optimizer}",
                f"+model.fp8_recipe={fp8_recipe}",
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


def run_benchmark(
    device: str = "cpu",
    batch_size: int = 2,
    seq_len: int = 256,
    steps: int = 20,
    compile_model: bool = False,
    optimizer_name: str = "adamw",
    fp8_recipe: str = "off",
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
    args = parser.parse_args()

    results = run_benchmark(
        device=args.device,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        steps=args.steps,
        compile_model=args.compile_model,
        optimizer_name=args.optimizer,
        fp8_recipe=args.fp8_recipe,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

