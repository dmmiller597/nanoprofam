import hydra
import pytest
from hydra import compose, initialize


def _build_model(tokenizer, optimizer: str = "adamw", fp8_recipe: str = "off"):
    with initialize(config_path="../../configs", version_base="1.3"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[
                "experiment=train_profam_example",
                "model._target_=src.nanoprofam.models.llama.NanoProFamLlamaLitModule",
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
    return hydra.utils.instantiate(cfg.model, tokenizer=tokenizer)


def test_muon_optimizer_path_is_guarded(profam_tokenizer):
    model = _build_model(profam_tokenizer, optimizer="muon_adamw", fp8_recipe="off")
    optim_dict = model.configure_optimizers()
    assert "optimizer" in optim_dict
    # If nanochat.optim is importable we get MuonAdamW, otherwise guarded fallback to AdamW.
    assert optim_dict["optimizer"].__class__.__name__ in {"MuonAdamW", "AdamW"}


def test_fp8_recipe_on_cpu_is_guarded(profam_tokenizer):
    model = _build_model(profam_tokenizer, optimizer="adamw", fp8_recipe="tensorwise")
    with pytest.warns(UserWarning, match="CUDA is not available"):
        model.setup("fit")

