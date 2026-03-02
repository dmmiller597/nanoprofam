import os

import numpy as np

from src.constants import BASEDIR
from src.data.objects import ProteinDocument
from src.data.tokenizers import ProFamTokenizer as LegacyTokenizer
from src.nanoprofam.data.tokenizers import ProFamTokenizer as NanoTokenizer


def _build_tokenizer(tok_cls):
    return tok_cls(
        tokenizer_file=os.path.join(BASEDIR, "data/profam_tokenizer.json"),
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="[start-of-document]",
        sep_token="[SEP]",
        mask_token="?",
        seq_struct_sep_token="|",
    )


def test_nanoprofam_tokenizer_matches_profam():
    legacy = _build_tokenizer(LegacyTokenizer)
    nano = _build_tokenizer(NanoTokenizer)

    doc = ProteinDocument(
        sequences=["ACDEFGHIK", "LMNPQRSTV", "WYACDEFGH"],
        identifier="fam-x",
    )
    legacy_tokens = legacy.encode(doc, document_token="[RAW]", add_final_sep=True)
    nano_tokens = nano.encode(doc, document_token="[RAW]", add_final_sep=True)

    assert legacy_tokens["input_ids"].tolist() == nano_tokens["input_ids"].tolist()
    legacy_decoded = legacy.decode_tokens(np.stack([legacy_tokens["input_ids"]], axis=0))
    nano_decoded = nano.decode_tokens(np.stack([nano_tokens["input_ids"]], axis=0))
    assert legacy_decoded == nano_decoded

