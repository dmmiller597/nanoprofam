import math
import warnings
from typing import Any, Dict

import torch
from transformers.optimization import get_scheduler

from src.models.base import BaseFamilyLitModule, load_checkpoint
from src.nanoprofam.utils import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


class NanoProFamBaseLitModule(BaseFamilyLitModule):
    """Base protein-LM module with optional performance features.

    Keeps ProFam training/scoring semantics but adds opt-in:
    - torch.compile model compilation
    - FP8 linear conversion (Hopper-only practical path)
    - Muon+AdamW mixed optimizer
    """

    def __init__(
        self,
        *args,
        optimizer: str = "adamw",
        compile_model: bool = False,
        fp8_recipe: str = "off",
        muon_momentum: float = 0.95,
        muon_beta2: float = 0.95,
        muon_ns_steps: int = 5,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.optimizer_name = optimizer
        self.compile_model = compile_model
        self.fp8_recipe = fp8_recipe
        self.muon_momentum = muon_momentum
        self.muon_beta2 = muon_beta2
        self.muon_ns_steps = muon_ns_steps
        self._optimizations_applied = False

    def setup(self, stage: str) -> None:
        super().setup(stage)
        if self._optimizations_applied:
            return

        if self.fp8_recipe != "off":
            self._enable_fp8()

        if self.compile_model:
            self._compile_model()

        self._optimizations_applied = True

    def _compile_model(self) -> None:
        try:
            self.model = torch.compile(self.model, dynamic=False)
            log.info("Enabled torch.compile for nanoprofam model.")
        except Exception as exc:  # pragma: no cover - best effort path
            warnings.warn(
                f"Failed to compile model, continuing without compile: {exc}",
                stacklevel=2,
            )

    def _enable_fp8(self) -> None:
        if self.device.type != "cuda":
            warnings.warn(
                "fp8_recipe was set but CUDA is not available; skipping FP8 conversion.",
                stacklevel=2,
            )
            return
        try:
            from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training
        except Exception as exc:  # pragma: no cover - optional dependency
            warnings.warn(
                "FP8 requested but nanochat.fp8 could not be imported. "
                f"Install/enable nanochat package to use this path. Error: {exc}",
                stacklevel=2,
            )
            return

        if self.fp8_recipe not in {"tensorwise"}:
            raise ValueError(
                f"Unsupported fp8 recipe '{self.fp8_recipe}'. Supported: tensorwise, off."
            )

        import torch.nn as nn

        def fp8_module_filter(mod: nn.Module, _fqn: str) -> bool:
            if not isinstance(mod, nn.Linear):
                return False
            if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
                return False
            if min(mod.in_features, mod.out_features) < 128:
                return False
            return True

        cfg = Float8LinearConfig.from_recipe_name(self.fp8_recipe)
        convert_to_float8_training(
            self.model, config=cfg, module_filter_fn=fp8_module_filter
        )
        log.info("Enabled FP8 linear conversion for nanoprofam model.")

    def _build_muon_optimizer(self):
        try:
            from nanochat.optim import MuonAdamW
        except Exception as exc:
            warnings.warn(
                "optimizer=muon_adamw requested but nanochat.optim is unavailable; "
                "falling back to AdamW.",
                stacklevel=2,
            )
            return torch.optim.AdamW(
                self.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
                betas=(0.9, 0.95),
                eps=self.eps,
            )

        matrix_params = []
        adamw_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            # Keep embeddings/lm_head/scalars in AdamW, matrices in Muon.
            if (
                param.ndim >= 2
                and "embed_tokens" not in name
                and not name.endswith("lm_head.weight")
            ):
                matrix_params.append(param)
            else:
                adamw_params.append(param)

        if not matrix_params:
            warnings.warn(
                "No matrix params found for Muon, falling back to AdamW.",
                stacklevel=2,
            )
            return torch.optim.AdamW(
                self.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
                betas=(0.9, 0.95),
                eps=self.eps,
            )

        param_groups = [
            {
                "kind": "adamw",
                "params": adamw_params,
                "lr": self.lr,
                "betas": (0.9, 0.95),
                "eps": self.eps,
                "weight_decay": self.weight_decay,
            }
        ]
        by_shape: dict[tuple[int, ...], list[torch.nn.Parameter]] = {}
        for p in matrix_params:
            by_shape.setdefault(tuple(p.shape), []).append(p)
        for shape in sorted(by_shape):
            param_groups.append(
                {
                    "kind": "muon",
                    "params": by_shape[shape],
                    "lr": self.lr,
                    "momentum": self.muon_momentum,
                    "ns_steps": self.muon_ns_steps,
                    "beta2": self.muon_beta2,
                    "weight_decay": self.weight_decay,
                }
            )

        return MuonAdamW(param_groups)

    def _maybe_add_scheduler(self, optimizer) -> Dict[str, Any]:
        optim_dict: Dict[str, Any] = {"optimizer": optimizer}
        if self.scheduler_name is None:
            return optim_dict

        if self.scheduler_name == "cosine_with_min_lr":
            scheduler = get_scheduler(
                self.scheduler_name,
                optimizer,
                num_warmup_steps=self.num_warmup_steps,
                num_training_steps=self.num_training_steps,
                scheduler_specific_kwargs={"min_lr_rate": 0.1},
            )
        elif self.scheduler_name == "warmup_stable_decay":
            if self.num_decay_steps is None:
                raise ValueError(
                    "num_decay_steps is required for warmup_stable_decay scheduler"
                )

            num_warmup_steps = self.num_warmup_steps
            num_decay_steps = self.num_decay_steps
            num_training_steps = self.num_training_steps
            num_decay_start_step = num_training_steps - num_decay_steps
            min_lr_ratio = 0.1

            def lr_lambda(current_step: int):
                if current_step < num_warmup_steps:
                    return float(current_step) / float(max(1, num_warmup_steps))
                if current_step < num_decay_start_step:
                    return 1.0
                progress = min(
                    1.0,
                    float(current_step - num_decay_start_step)
                    / float(max(1, num_decay_steps)),
                )
                return (
                    max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
                    * (1.0 - min_lr_ratio)
                    + min_lr_ratio
                )

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        else:
            scheduler = get_scheduler(
                self.scheduler_name,
                optimizer,
                num_warmup_steps=self.num_warmup_steps,
                num_training_steps=self.num_training_steps,
            )

        optim_dict["lr_scheduler"] = {"scheduler": scheduler, "interval": "step"}
        return optim_dict

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer_name = (self.optimizer_name or "adamw").lower()
        if optimizer_name == "adamw":
            return super().configure_optimizers()
        if optimizer_name != "muon_adamw":
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")

        trainer = getattr(self, "_trainer", None)
        world_size = trainer.world_size if trainer is not None else 1
        if world_size > 1:
            warnings.warn(
                "Muon optimizer path is currently gated to single-process training. "
                "Falling back to AdamW.",
                stacklevel=2,
            )
            return super().configure_optimizers()

        optimizer = self._build_muon_optimizer()
        return self._maybe_add_scheduler(optimizer)

