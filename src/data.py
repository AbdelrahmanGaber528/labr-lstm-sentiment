"""Loading the LABR splits, building the vocabulary, and batching with real lengths."""

from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
LABEL_NAMES = ["Negative", "Neutral", "Positive"]  # 0: 1-2 stars, 1: 3 stars, 2: 4-5 stars
PAD, UNK = "<PAD>", "<UNK>"
PAD_ID, UNK_ID = 0, 1


def load_splits(dedup: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read train / validation / test CSVs (columns: rating, review, label).

    dedup=True removes leakage:
      - the same review text twice inside one split -> keep the first;
      - a validation review whose text is also in train -> dropped from validation;
      - a test review whose text is in train or validation -> dropped from test.
    Train only loses its own exact duplicates (48,181 -> 48,080).
    """
    splits = {}
    for name, file in [("train", "train_set.csv"), ("val", "validation_set.csv"), ("test", "test_set.csv")]:
        df = pd.read_csv(SPLITS_DIR / file)
        df["review"] = df["review"].astype(str).str.strip()
        splits[name] = df

    if dedup:
        seen: set[str] = set()
        for name in ["train", "val", "test"]:
            df = splits[name].drop_duplicates(subset="review", keep="first")
            if name != "train":
                df = df[~df["review"].isin(seen)]
            seen |= set(df["review"])
            splits[name] = df.reset_index(drop=True)

    return splits["train"], splits["val"], splits["test"]


def build_vocab(token_lists: list[list[str]], max_size: int | None = None, min_freq: int = 1) -> dict[str, int]:
    """Word -> id, built from TRAIN tokens only. Most frequent words get the smallest ids.

    max_size counts real words only (PAD and UNK are added on top).
    Words outside the vocabulary become UNK at encoding time.
    """
    counts = Counter(tok for tokens in token_lists for tok in tokens)
    words = [w for w, c in counts.most_common() if c >= min_freq]
    if max_size is not None:
        words = words[:max_size]
    vocab = {PAD: PAD_ID, UNK: UNK_ID}
    for w in words:
        vocab[w] = len(vocab)
    return vocab


def encode(tokens: list[str], vocab: dict[str, int], max_len: int) -> list[int]:
    """Tokens -> ids, cut to max_len. An empty review becomes [UNK] so its length is never 0
    (pack_padded_sequence cannot handle length 0)."""
    ids = [vocab.get(t, UNK_ID) for t in tokens[:max_len]]
    return ids or [UNK_ID]


class ReviewDataset(Dataset):
    """Holds encoded reviews WITHOUT padding. Padding happens per batch in collate_batch."""

    def __init__(self, token_lists: list[list[str]], labels, vocab: dict[str, int], max_len: int):
        self.ids = [encode(t, vocab, max_len) for t in token_lists]
        self.labels = [int(y) for y in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> tuple[list[int], int]:
        return self.ids[i], self.labels[i]


def make_collate(fixed_len: int | None = None):
    """Return a collate function that pads a batch and returns (ids, lengths, labels).

    fixed_len=None: pad to the longest review in the batch (used with packing).
    fixed_len=100:  pad every review to 100, like the original code / the paper (used without packing).

    ids:     (batch, width) with PAD_ID after the real tokens
    lengths: (batch,) real number of tokens -> used by pack_padded_sequence
    labels:  (batch,)
    """

    def collate(batch: list[tuple[list[int], int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lengths = torch.tensor([len(ids) for ids, _ in batch], dtype=torch.long)
        width = fixed_len or int(lengths.max())
        padded = torch.full((len(batch), width), PAD_ID, dtype=torch.long)
        for row, (ids, _) in enumerate(batch):
            padded[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        labels = torch.tensor([y for _, y in batch], dtype=torch.long)
        return padded, lengths, labels

    return collate
