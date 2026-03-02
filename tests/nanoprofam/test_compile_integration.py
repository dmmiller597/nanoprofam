import hydra
import torch
from hydra import compose, initialize


def _build_model(tokenizer, compile_model: bool):
    with initialize(config_path="../../configs", version_base="1.3"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[
                "experiment=train_profam_example",
                "model._target_=src.nanoprofam.models.llama.NanoProFamLlamaLitModule",
                "model.optimizer=adamw",
                f"+model.compile_model={'true' if compile_model else 'false'}",
                "+model.fp8_recipe=off",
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
    return hydra.utils.instantiate(cfg.model, tokenizer=tokenizer)


def test_compile_flag_triggers_torch_compile(monkeypatch, profam_tokenizer):
    model = _build_model(profam_tokenizer, compile_model=True)
    called = {"count": 0}

    def _fake_compile(module, dynamic=False):
        called["count"] += 1
        called["dynamic"] = dynamic
        return module

    monkeypatch.setattr(torch, "compile", _fake_compile)
    model.setup("fit")

    assert called["count"] == 1
    assert called["dynamic"] is False

