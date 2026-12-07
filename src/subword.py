"""Subword tokenization with SentencePiece.

Why: with a 10k word vocabulary, 28.7% of validation words become <UNK>, because Arabic glues
و / ال / pronouns onto words ("وبالكتاب", "كتابها"...), so one word has many surface forms.
SentencePiece learns frequent word PIECES from the training reviews only, e.g.
"وبالكتاب" -> ["▁و", "بال", "كتاب"], so almost every word can be built from known pieces.

The input is the already-cleaned word tokens (same preprocessing as the word model),
so the only thing that changes in a subword experiment is how words are split.
"""

import hashlib
from pathlib import Path

import sentencepiece as spm


def train_spm(train_tokens: list[list[str]], vocab_size: int, model_type: str, out_dir: Path, tag: str) -> spm.SentencePieceProcessor:
    """Train on TRAIN reviews only (no val/test leakage). Cached by tag + size + type."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"spm_{tag}_{model_type}{vocab_size}"
    model_file = prefix.with_suffix(".model")
    if not model_file.exists():
        corpus = out_dir / f"spm_{tag}_train.txt"
        corpus.write_text("\n".join(" ".join(t) for t in train_tokens if t), encoding="utf-8")
        spm.SentencePieceTrainer.train(
            input=str(corpus), model_prefix=str(prefix), vocab_size=vocab_size, model_type=model_type,
            character_coverage=1.0,          # Arabic alphabet is small: keep every character
            pad_id=-1, unk_id=0, bos_id=-1, eos_id=-1,  # our own vocab adds <PAD>/<UNK>; no sentence markers
            input_sentence_size=2_000_000, shuffle_input_sentence=True, num_threads=4,
            minloglevel=2,
        )
    return spm.SentencePieceProcessor(model_file=str(model_file))


def to_pieces(sp: spm.SentencePieceProcessor, token_lists: list[list[str]]) -> list[list[str]]:
    """Each review (list of words) -> list of pieces. The model then sees pieces instead of words."""
    texts = [" ".join(t) for t in token_lists]
    return sp.encode(texts, out_type=str)


def cache_tag(mode: str, keep_negations: bool, dedup: bool) -> str:
    return hashlib.md5(f"{mode}{keep_negations}{dedup}".encode()).hexdigest()[:8] + f"_{mode}"
