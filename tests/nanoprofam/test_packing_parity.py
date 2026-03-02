import numpy as np

from src.data.processors.batch_transforms import pack_batches as legacy_pack_batches
from src.nanoprofam.data.processors.batch_transforms import pack_batches as nano_pack_batches


def _normalize_packed(batch_dict):
    normalized = {}
    for key, vals in batch_dict.items():
        normalized[key] = []
        for v in vals:
            if isinstance(v, np.ndarray):
                normalized[key].append(v.tolist())
            else:
                normalized[key].append(v)
    return normalized


def test_nanoprofam_pack_batches_matches_profam(profam_tokenizer):
    bos = profam_tokenizer.bos_token_id
    examples = [
        {"input_ids": np.array([bos, 20, 21, 22, 23, 24], dtype=np.int64)},
        {"input_ids": np.array([bos, 25, 26, 27], dtype=np.int64)},
        {"input_ids": np.array([bos, 28, 29, 30, 31], dtype=np.int64)},
        {"input_ids": np.array([bos, 32, 33], dtype=np.int64)},
    ]

    legacy = legacy_pack_batches(
        examples,
        max_tokens_per_batch=10,
        tokenizer=profam_tokenizer,
        allow_split_packed_documents=False,
    )
    nano = nano_pack_batches(
        examples,
        max_tokens_per_batch=10,
        tokenizer=profam_tokenizer,
        allow_split_packed_documents=False,
    )

    assert _normalize_packed(legacy) == _normalize_packed(nano)

