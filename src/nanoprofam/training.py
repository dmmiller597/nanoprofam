"""Nanoprofam-native training entry logic."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import hydra
import lightning as L
import torch
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, open_dict

from src.nanoprofam.utils import (
    RankedLogger,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    save_profiler,
    setup_profiler,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)


@task_wrapper
def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train/evaluate with nanoprofam defaults and utility wiring."""
    log.info(f"Output dir: {cfg.paths.output_dir}")

    if cfg.get("float32_matmul_precision", None) is not None:
        log.info(f"Setting float32_matmul_precision to {cfg.float32_matmul_precision}")
        torch.set_float32_matmul_precision(cfg.float32_matmul_precision)

    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    tokenizer = hydra.utils.instantiate(cfg.tokenizer)
    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(
        cfg.data,
        tokenizer=tokenizer,
        _convert_="partial",
    )
    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model, tokenizer=tokenizer)

    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = instantiate_callbacks(
        cfg.get("callbacks"), extra_callbacks_cfg=cfg.get("extra_callbacks")
    )

    if cfg.get("logger") and "wandb" in cfg.get("logger"):
        with open_dict(cfg):
            if cfg.logger.wandb.get("name") is None:
                num_params = sum(p.numel() for p in model.parameters())
                params_str = (
                    f"{num_params / 1_000_000_000:.3g}B"
                    if num_params >= 1_000_000_000
                    else f"{num_params / 1_000_000:.3g}M"
                )
                tags_str = "||".join(cfg.tags) if cfg.get("tags") else ""
                cfg.logger.wandb.name = (
                    f"{tags_str}-{params_str}" if tags_str else params_str
                )

    log.info("Instantiating loggers...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    profiler_name = cfg.trainer.profiler.name
    log.info(f"Instantiating profiler <{profiler_name}>")
    profiler = setup_profiler(cfg=cfg.trainer.profiler, log=log)

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(
        cfg.trainer,
        callbacks=callbacks,
        logger=logger,
        profiler=profiler,
    )

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    if cfg.get("train"):
        if cfg.get("ckpt_path"):
            log.info(f"Resuming training from checkpoint: {cfg.get('ckpt_path')}")
            if cfg.get("override_optimizer_on_load"):
                log.info(
                    "Will override optimizer and scheduler states from checkpoint with current config values"
                )
        log.info("Starting training!")
        try:
            trainer.fit(
                model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path")
            )
        finally:
            save_profiler(profiler=profiler, stage="train", log=log)

    train_metrics = trainer.callback_metrics

    if cfg.get("test"):
        log.info("Starting testing!")
        ckpt_path = trainer.checkpoint_callback.best_model_path
        if ckpt_path == "":
            log.warning("Best ckpt not found! Using config ckpt path...")
            ckpt_path = cfg.get("ckpt_path")
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        log.info(f"Best ckpt path: {ckpt_path}")

    test_metrics = trainer.callback_metrics
    metric_dict = {**train_metrics, **test_metrics}
    return metric_dict, object_dict
