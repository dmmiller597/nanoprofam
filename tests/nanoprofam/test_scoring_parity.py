import hydra
import numpy as np
import torch
from hydra import compose, initialize

from src.data.tokenizers import ProFamTokenizer
from src.nanoprofam.models.llama import NanoProFamLlamaLitModule


def _build_model(tokenizer: ProFamTokenizer, target: str):
    with initialize(config_path="../../configs", version_base="1.3"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[
                "experiment=train_profam_example",
                f"model._target_={target}",
                "model.scheduler_name=inverse_sqrt",
                "model.lr=1e-3",
                "model.pass_res_pos_in_doc_as_position_ids=false",
                "model.config.hidden_size=64",
                "model.config.intermediate_size=128",
                "model.config.num_attention_heads=4",
                "model.config.num_hidden_layers=1",
                "model.config.num_key_value_heads=4",
                "model.config.max_position_embeddings=2048",
                "model.config.scoring_max_tokens=10240",
                "model.config.attn_implementation=null",
            ],
        )
    return hydra.utils.instantiate(cfg.model, tokenizer=tokenizer)


@torch.no_grad()
def test_nanoprofam_scoring_matches_profam(test_model, proteingym_batch):
    tokenizer = test_model.tokenizer
    legacy_model = _build_model(tokenizer, "src.models.llama.LlamaLitModule").eval()
    nano_model = _build_model(
        tokenizer, "src.nanoprofam.models.llama.NanoProFamLlamaLitModule"
    ).eval()
    assert isinstance(nano_model, NanoProFamLlamaLitModule)

    nano_model.load_state_dict(legacy_model.state_dict(), strict=True)

    input_ids = proteingym_batch["input_ids"]
    completion_ids = proteingym_batch["completion_ids"][:, :2]

    legacy_scores = legacy_model.score_seqs(
        input_ids=input_ids,
        completion_ids=completion_ids,
        use_cache=True,
        batch_size=1,
    )
    nano_scores = nano_model.score_seqs(
        input_ids=input_ids,
        completion_ids=completion_ids,
        use_cache=True,
        batch_size=1,
    )

    assert np.isclose(legacy_scores, nano_scores).all()

