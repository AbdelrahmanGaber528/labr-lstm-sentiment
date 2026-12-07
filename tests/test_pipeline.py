from itertools import combinations

import pytest
import torch

from src.data import (
    PAD,
    PAD_ID,
    UNK,
    UNK_ID,
    ReviewDataset,
    build_vocab,
    encode,
    load_splits,
    make_collate,
)
from src.model import BiLSTMClassifier
from src.text import NEGATION_WORDS, preprocess


@pytest.mark.parametrize("mode", ["paper", "custom"])
def test_negation_can_be_retained_or_removed(mode):
    review = "لا أنصح بالكتاب"
    assert "لا" in NEGATION_WORDS
    assert "لا" in preprocess(review, mode=mode, keep_negations=True)
    assert "لا" not in preprocess(review, mode=mode, keep_negations=False)


def test_removing_diacritics_does_not_split_words():
    assert preprocess("كِتَابٌ جَمِيلٌ", mode="paper") == ["كتاب", "جميل"]


def test_dedup_removes_overlap_and_only_train_self_duplicates():
    # Audit split membership only. No test predictions or metrics are computed.
    train, val, test = load_splits(dedup=True)
    raw_train, _, _ = load_splits(dedup=False)

    for name, split in (("train", train), ("val", val), ("test", test)):
        assert split["review"].is_unique, f"Duplicate text inside {name}"
    for left, right in combinations((train, val, test), 2):
        assert set(left["review"]).isdisjoint(right["review"])
    # Train only loses its own exact duplicates (decided 2026-12-06): 48,181 -> 48,080.
    assert len(train) == raw_train["review"].nunique()


def test_vocab_limits_train_words_and_maps_unseen_words_to_unk():
    train = [["كتاب", "رواية"], ["كتاب", "صفحة"], ["كتاب", "رواية"]]
    validation = ["مؤلف"]
    vocab = build_vocab(train, max_size=2)

    # max_size limits real words. The two special IDs are reserved separately.
    assert vocab == {PAD: 0, UNK: 1, "كتاب": 2, "رواية": 3}
    assert encode(validation, vocab, max_len=10) == [UNK_ID]


def test_empty_review_has_one_token():
    assert encode([], build_vocab([]), max_len=100) == [UNK_ID]


@pytest.mark.parametrize("fixed_len", [None, 5])
def test_collate_preserves_lengths_and_adds_padding_on_the_right(fixed_len):
    tokens = [["كتاب"], ["رواية", "جميلة", "جدا"], []]
    vocab = build_vocab(tokens)
    dataset = ReviewDataset(tokens, [0, 2, 1], vocab, max_len=2)
    ids, lengths, labels = make_collate(fixed_len)(list(dataset))
    width = fixed_len or 2

    assert lengths.tolist() == [1, 2, 1]
    assert labels.tolist() == [0, 2, 1]
    assert ids.tolist() == [
        [vocab["كتاب"]] + [PAD_ID] * (width - 1),
        [vocab["رواية"], vocab["جميلة"]] + [PAD_ID] * (width - 2),
        [UNK_ID] + [PAD_ID] * (width - 1),
    ]


@pytest.mark.parametrize("pooling", ["last", "mean_max"])
@pytest.mark.parametrize("packing", [True, False])
def test_logits_change_with_extra_padding_only_without_packing(pooling, packing):
    batch = [([2, 3], 0), ([4, 5, 6, 7], 2)]
    dynamic_ids, dynamic_lengths, _ = make_collate()(batch)
    fixed_ids, fixed_lengths, _ = make_collate(fixed_len=200)(batch)

    # Seed the weights so the comparison is repeatable across test runs.
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(42)
        model = BiLSTMClassifier(
            vocab_size=8, embed_dim=8, hidden_size=4, pooling=pooling, packing=packing
        ).eval()
        dynamic_logits = model(dynamic_ids, dynamic_lengths)
        fixed_logits = model(fixed_ids, fixed_lengths)

    assert dynamic_logits.shape == fixed_logits.shape == (len(batch), 3)
    assert torch.allclose(dynamic_logits[0], fixed_logits[0]) == packing


def test_norm_mode_normalizes_without_stemming_and_keeps_negation():
    tokens = preprocess("لا أنصح بالمكتبة", mode="norm")
    assert tokens == ["لا", "انصح", "بالمكتبه"]


def test_subword_pieces_cover_unseen_words(tmp_path):
    from src.subword import to_pieces, train_spm

    train = [["الكتاب", "جميل", "جدا"], ["كتاب", "ممل"], ["والكتاب", "رائع"], ["الكاتب", "ممتاز"]] * 50
    sp = train_spm(train, vocab_size=18, model_type="unigram", out_dir=tmp_path, tag="t")
    pieces = to_pieces(sp, [["وبالكتاب"]])[0]
    # an unseen word is split into known pieces instead of one <UNK>
    assert len(pieces) > 1 and "".join(pieces).replace("▁", "") == "وبالكتاب"
