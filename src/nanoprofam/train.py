from typing import Optional

import hydra
import rootutils
from omegaconf import DictConfig, open_dict

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.train import train
from src.nanoprofam.utils import check_config, extras, get_metric_value


@hydra.main(version_base="1.3", config_path="../../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    extras(cfg)
    with open_dict(cfg):
        # Default nanoprofam entrypoint keeps train.yaml surface, but swaps model target.
        if cfg.model.get("_target_") == "src.models.llama.LlamaLitModule":
            cfg.model._target_ = "src.nanoprofam.models.llama.NanoProFamLlamaLitModule"
    check_config(cfg)
    metric_dict, _ = train(cfg)
    return get_metric_value(metric_dict=metric_dict, metric_name=cfg.get("optimized_metric"))


if __name__ == "__main__":
    main()

