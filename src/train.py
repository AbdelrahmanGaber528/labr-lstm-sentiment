"""Train one BiLSTM experiment and evaluate it on the VALIDATION set only.

Example (the paper's settings, R0):
    python -m src.train --name R0_paper --no-packing --no-keep-negations --max-len 100 --epochs 20 --patience 0

Every run writes runs/<name>_s<seed>/ with:
    checkpoint.pt   best epoch by validation macro F1 (weights + config + vocab)
    history.json    per-epoch train/val loss, val accuracy, val macro F1
    metrics.json    validation metrics of the best epoch (+ of the last epoch)
    curves.png      train/val loss and val macro F1 curves
and appends one row to results/experiments.csv.
The test set is NOT used here (see src/evaluate_test.py, run once at the end).
"""

import argparse
import os
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

from src.data import LABEL_NAMES, PROJECT_ROOT, ReviewDataset, build_vocab, load_splits, make_collate
from src.model import BiLSTMClassifier, count_parameters
from src.text import preprocess
from src.subword import cache_tag, to_pieces, train_spm

CACHE_DIR = PROJECT_ROOT / "data" / "cache"
RUNS_DIR = PROJECT_ROOT / "runs"
RESULTS_CSV = PROJECT_ROOT / "results" / "experiments.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    """Same seed -> same weights init, same shuffling, same dropout masks."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic GPU matmuls
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def tokenized_splits(mode: str, keep_negations: bool, dedup: bool):
    """Tokenizing 60k reviews takes a while, so the result is cached on disk per setting."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"tokens_{mode}_neg{int(keep_negations)}_dedup{int(dedup)}.pkl"
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    out = {}
    for name, df in zip(["train", "val", "test"], load_splits(dedup=dedup)):
        out[name] = {
            "tokens": [preprocess(t, mode=mode, keep_negations=keep_negations) for t in df["review"]],
            "labels": df["label"].astype(int).tolist(),
            "reviews": df["review"].tolist(),
        }
    with open(cache, "wb") as f:
        pickle.dump(out, f)
    return out


def load_pretrained(path: str, vocab: dict[str, int], dim: int) -> tuple[torch.Tensor, float]:
    """Read a word2vec/fastText text file (.vec) line by line and keep only our vocabulary words.
    Words not found keep a small random vector. Returns (matrix, coverage)."""
    matrix = torch.randn(len(vocab), dim) * 0.1
    matrix[0] = 0  # PAD
    found = 0
    opener = open
    if path.endswith(".gz"):
        import gzip

        opener = gzip.open
    with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) != dim + 1:
                continue  # header line or broken line
            idx = vocab.get(parts[0])
            if idx is not None and idx > 1:
                matrix[idx] = torch.tensor([float(v) for v in parts[1:]])
                found += 1
    return matrix, found / max(1, len(vocab) - 2)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device = DEVICE) -> tuple[float, list[int], list[int], np.ndarray]:
    model.eval()
    total_loss, n, y_true, y_pred, probs = 0.0, 0, [], [], []
    for ids, lengths, labels in loader:
        ids, labels = ids.to(device), labels.to(device)  # lengths stay on CPU (pack_padded_sequence wants that)
        logits = model(ids, lengths)
        total_loss += criterion(logits, labels).item() * len(labels)
        n += len(labels)
        y_true += labels.tolist()
        y_pred += logits.argmax(1).tolist()
        probs.append(torch.softmax(logits, 1).cpu().numpy())
    return total_loss / n, y_true, y_pred, np.concatenate(probs)


def metrics(y_true: list[int], y_pred: list[int]) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    m = {"accuracy": accuracy_score(y_true, y_pred), "macro_f1": f1_score(y_true, y_pred, average="macro")}
    for i, name in enumerate(LABEL_NAMES):
        m[f"precision_{name}"], m[f"recall_{name}"], m[f"f1_{name}"] = float(p[i]), float(r[i]), float(f[i])
    m["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    return m


def save_curves(history: list[dict], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], "o-", label="train loss")
    ax[0].plot(ep, [h["val_loss"] for h in history], "s-", label="validation loss")
    ax[0].set_xlabel("epoch"), ax[0].set_ylabel("loss"), ax[0].legend(), ax[0].grid(alpha=0.3)
    ax[1].plot(ep, [h["val_macro_f1"] for h in history], "o-", color="tab:green", label="val macro F1")
    ax[1].plot(ep, [h["val_accuracy"] for h in history], "s-", color="tab:gray", label="val accuracy")
    ax[1].set_xlabel("epoch"), ax[1].legend(), ax[1].grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def append_result(row: dict) -> None:
    import csv

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if RESULTS_CSV.exists():
        with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    rows.append(row)
    # union of columns, so adding a new option later doesn't shift the old rows
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


def parse_args(argv=None) -> argparse.Namespace:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--name", required=True)
    a.add_argument("--note", default="", help="what changed vs the previous experiment")
    a.add_argument("--seed", type=int, default=42)
    # data
    a.add_argument("--mode", choices=["paper", "custom", "norm"], default="paper")
    a.add_argument("--subword", type=int, default=0, help="SentencePiece vocab size; 0 = whole words (the paper)")
    a.add_argument("--subword-type", choices=["unigram", "bpe"], default="unigram")
    a.add_argument("--keep-negations", action=argparse.BooleanOptionalAction, default=True)
    a.add_argument("--dedup", action=argparse.BooleanOptionalAction, default=True)
    a.add_argument("--max-len", type=int, default=100)
    a.add_argument("--vocab-size", type=int, default=None, help="keep the N most frequent train words")
    a.add_argument("--min-freq", type=int, default=1)
    # model
    a.add_argument("--embed-dim", type=int, default=128)
    a.add_argument("--hidden", type=int, default=64)
    a.add_argument("--layers", type=int, default=1)
    a.add_argument("--dropout", type=float, default=0.3)
    a.add_argument("--packing", action=argparse.BooleanOptionalAction, default=True)
    a.add_argument("--spatial-dropout", action=argparse.BooleanOptionalAction, default=True)
    a.add_argument("--pooling", choices=["last", "mean_max"], default="last")
    a.add_argument("--pretrained", default=None, help="path to a .vec / .vec.gz file")
    a.add_argument("--freeze-embedding", action="store_true")
    # training
    a.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--weight-decay", type=float, default=0.0)
    a.add_argument("--batch", type=int, default=32)
    a.add_argument("--epochs", type=int, default=20)
    a.add_argument("--patience", type=int, default=3, help="early stopping on val macro F1; 0 = train all epochs")
    a.add_argument("--class-weights", action=argparse.BooleanOptionalAction, default=False)
    a.add_argument("--grad-clip", type=float, default=0.0)
    a.add_argument("--threads", type=int, default=0)
    a.add_argument("--limit", type=int, default=0, help="debug only: use the first N train/val reviews")
    return a.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    set_seed(args.seed)
    run_dir = RUNS_DIR / f"{args.name}_s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    data = tokenized_splits(args.mode, args.keep_negations, args.dedup)
    if args.limit:  # quick smoke test, never used for reported results
        data = {k: {f: v[f][: args.limit] for f in v} for k, v in data.items()}
    if args.subword:
        sp = train_spm(data["train"]["tokens"], args.subword, args.subword_type, CACHE_DIR,
                       cache_tag(args.mode, args.keep_negations, args.dedup))
        data = {k: v | {"tokens": to_pieces(sp, v["tokens"])} for k, v in data.items()}
        print(f"subword: {args.subword_type} {args.subword} pieces, e.g. {data['train']['tokens'][0][:12]}")
    vocab = build_vocab(data["train"]["tokens"], max_size=args.vocab_size, min_freq=args.min_freq)

    pretrained, coverage = None, None
    if args.pretrained:
        pretrained, coverage = load_pretrained(args.pretrained, vocab, args.embed_dim)
        print(f"pretrained coverage: {coverage:.1%} of vocabulary")

    fixed_len = None if args.packing else args.max_len  # without packing: pad everything to max_len like the paper
    collate = make_collate(fixed_len)
    train_ds = ReviewDataset(data["train"]["tokens"], data["train"]["labels"], vocab, args.max_len)
    val_ds = ReviewDataset(data["val"]["tokens"], data["val"]["labels"], vocab, args.max_len)
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, collate_fn=collate)

    model = BiLSTMClassifier(
        vocab_size=len(vocab), embed_dim=args.embed_dim, hidden_size=args.hidden, num_layers=args.layers,
        dropout=args.dropout, packing=args.packing, spatial_dropout=args.spatial_dropout,
        pooling=args.pooling, pretrained=pretrained, freeze_embedding=args.freeze_embedding,
    )
    n_params = count_parameters(model)
    model.to(DEVICE)

    weights = None
    if args.class_weights:
        # "balanced": weight_c = n_samples / (n_classes * count_c) -> rare classes (Neutral) count more.
        y = np.array(data["train"]["labels"])
        weights = torch.tensor(compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y), dtype=torch.float)
    criterion = nn.CrossEntropyLoss(weight=weights.to(DEVICE) if weights is not None else None)
    eval_criterion = nn.CrossEntropyLoss()  # validation loss always unweighted, so runs are comparable
    opt_cls = torch.optim.Adam if args.optimizer == "adam" else torch.optim.AdamW
    optimizer = opt_cls(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f"[{run_dir.name}] device={DEVICE} vocab={len(vocab):,} params={n_params:,} train={len(train_ds):,} val={len(val_ds):,}")
    history, best, best_epoch, bad_epochs = [], -1.0, 0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run_loss, seen = time.time(), 0.0, 0
        for ids, lengths, labels in train_loader:
            ids, labels = ids.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(ids, lengths), labels)
            loss.backward()
            if args.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            run_loss += loss.item() * len(labels)
            seen += len(labels)

        val_loss, y_true, y_pred, _ = predict(model, val_loader, eval_criterion)
        m = metrics(y_true, y_pred)
        history.append({
            "epoch": epoch, "train_loss": run_loss / seen, "val_loss": val_loss,
            "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"], "seconds": time.time() - t0,
        })
        print(f"  epoch {epoch:2d} | train {run_loss / seen:.3f} | val loss {val_loss:.3f} "
              f"| val acc {m['accuracy']:.4f} | val macroF1 {m['macro_f1']:.4f} | {time.time() - t0:.0f}s", flush=True)

        if m["macro_f1"] > best:
            best, best_epoch, bad_epochs, best_metrics = m["macro_f1"], epoch, 0, m
            torch.save({"model_state_dict": model.state_dict(), "config": vars(args) | {"vocab_size": len(vocab)},
                        "vocab": vocab, "epoch": epoch}, run_dir / "checkpoint.pt")
        else:
            bad_epochs += 1
            if args.patience and bad_epochs >= args.patience:
                print(f"  early stop: no val macro F1 gain for {args.patience} epochs")
                break
    last_metrics = m
    train_minutes = (time.time() - start) / 60

    save_curves(history, run_dir / "curves.png", f"{args.name} (seed {args.seed})")
    result = {"best_epoch": best_epoch, "best": best_metrics, "last_epoch": history[-1]["epoch"], "last": last_metrics,
              "params": n_params, "vocab_size": len(vocab), "train_minutes": train_minutes,
              "pretrained_coverage": coverage, "args": vars(args)}
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2))

    append_result({
        "name": args.name, "seed": args.seed, "note": args.note,
        "val_macro_f1": round(best_metrics["macro_f1"], 4), "val_accuracy": round(best_metrics["accuracy"], 4),
        "f1_neg": round(best_metrics["f1_Negative"], 4), "f1_neu": round(best_metrics["f1_Neutral"], 4),
        "f1_pos": round(best_metrics["f1_Positive"], 4),
        "recall_neu": round(best_metrics["recall_Neutral"], 4), "precision_neu": round(best_metrics["precision_Neutral"], 4),
        "best_epoch": best_epoch, "last_epoch_macro_f1": round(last_metrics["macro_f1"], 4),
        "params": n_params, "vocab": len(vocab), "minutes": round(train_minutes, 1),
        "mode": args.mode, "subword": args.subword, "keep_neg": args.keep_negations, "dedup": args.dedup, "max_len": args.max_len,
        "embed": args.embed_dim, "hidden": args.hidden, "layers": args.layers, "packing": args.packing,
        "spatial": args.spatial_dropout, "pooling": args.pooling, "pretrained": bool(args.pretrained),
        "class_w": args.class_weights, "opt": args.optimizer, "lr": args.lr, "batch": args.batch,
    })
    print(f"[{run_dir.name}] best epoch {best_epoch}: val macroF1 {best:.4f} acc {best_metrics['accuracy']:.4f} "
          f"| last epoch macroF1 {last_metrics['macro_f1']:.4f} | {train_minutes:.1f} min")
    return result


if __name__ == "__main__":
    main()
