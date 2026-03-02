from typing import Optional

from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from src.nanoprofam.models.base import NanoProFamBaseLitModule


class NanoProFamLlamaLitModule(NanoProFamBaseLitModule):
    def __init__(
        self,
        config: LlamaConfig,
        tokenizer: PreTrainedTokenizerFast,
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        scheduler_name: Optional[str] = None,
        num_warmup_steps: int = 1000,
        num_training_steps: Optional[int] = None,
        num_decay_steps: Optional[int] = None,
        scoring_max_tokens: int = 10240,
        use_kv_cache_for_scoring: bool = True,
        pass_res_pos_in_doc_as_position_ids: bool = True,
        optimizer: str = "adamw",
        compile_model: bool = False,
        fp8_recipe: str = "off",
        override_optimizer_on_load: bool = False,
    ) -> None:
        model = LlamaForCausalLM(config)
        super().__init__(
            model,
            tokenizer,
            lr=lr,
            weight_decay=weight_decay,
            scheduler_name=scheduler_name,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            num_decay_steps=num_decay_steps,
            scoring_max_tokens=scoring_max_tokens,
            use_kv_cache_for_scoring=use_kv_cache_for_scoring,
            pass_res_pos_in_doc_as_position_ids=pass_res_pos_in_doc_as_position_ids,
            optimizer=optimizer,
            compile_model=compile_model,
            fp8_recipe=fp8_recipe,
            override_optimizer_on_load=override_optimizer_on_load,
        )

