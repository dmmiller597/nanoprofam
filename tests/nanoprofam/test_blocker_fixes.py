import pytest
from hydra import compose, initialize

from src.data.samplers import MaxTokensDynamicBatchSampler
from src.utils.config_validation import check_config


class _DummyDataset:
    def __len__(self):
        return 10

    def __getitem__(self, idx):
        return {"input_ids": list(range(idx + 1))}


def test_sampler_batch_size_mode_emits_expected_batches():
    ds = _DummyDataset()
    sampler = MaxTokensDynamicBatchSampler(
        dataset=ds,
        size_fn=lambda x: len(x["input_ids"]),
        world_size=1,
        rank=0,
        batch_size=4,
    )
    batches = list(iter(sampler))
    assert batches == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


def test_check_config_enforces_packing_constraints():
    with initialize(config_path="../../configs", version_base="1.3"):
        cfg = compose(
            config_name="train.yaml",
            overrides=[
                "experiment=train_profam_example",
                "data.pack_to_max_tokens=1024",
                "data.batch_size=2",
            ],
        )
    with pytest.raises(AssertionError, match="batch_size must be 1"):
        check_config(cfg)

