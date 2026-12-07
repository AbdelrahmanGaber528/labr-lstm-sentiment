"""Evaluate trained runs on the TEST set. Run this ONCE, after every choice was made on validation.

    python -m src.evaluate_test                 # every run in runs/
    python -m src.evaluate_test --runs R0_paper_s42 E3_packing_s42

For every run it rebuilds the same preprocessing (and the same SentencePiece model for subword runs),
loads the best checkpoint (picked by validation macro F1 during training) and writes:
    runs/<run>/test_metrics.json       accuracy, macro F1, per-class P/R/F1, confusion matrix
    runs/<run>/confusion_matrix.png
    results/test_results.csv           one row per run
    results/test_summary.csv           mean and std over seeds per model
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data import LABEL_NAMES, PROJECT_ROOT, ReviewDataset, make_collate
from src.model import BiLSTMClassifier
from src.subword import cache_tag, to_pieces, train_spm
from src.train import CACHE_DIR, DEVICE, RUNS_DIR, metrics, predict, tokenized_splits

RESULTS = PROJECT_ROOT / "results"


def save_confusion(cm: list[list[int]], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), LABEL_NAMES), ax.set_yticks(range(3), LABEL_NAMES)
    ax.set_xlabel("predicted"), ax.set_ylabel("true")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate_run(run_dir: Path) -> dict:
    ckpt = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    cfg, vocab = ckpt["config"], ckpt["vocab"]

    data = tokenized_splits(cfg["mode"], cfg["keep_negations"], cfg["dedup"])
    test = data["test"]
    tokens = test["tokens"]
    if cfg.get("subword"):
        # same train text + same settings -> the cached SentencePiece model of the training run
        sp = train_spm(data["train"]["tokens"], cfg["subword"], cfg["subword_type"], CACHE_DIR,
                       cache_tag(cfg["mode"], cfg["keep_negations"], cfg["dedup"]))
        tokens = to_pieces(sp, tokens)

    model = BiLSTMClassifier(
        vocab_size=len(vocab), embed_dim=cfg["embed_dim"], hidden_size=cfg["hidden"], num_layers=cfg["layers"],
        dropout=cfg["dropout"], packing=cfg["packing"], spatial_dropout=cfg["spatial_dropout"], pooling=cfg["pooling"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)

    collate = make_collate(None if cfg["packing"] else cfg["max_len"])
    loader = DataLoader(ReviewDataset(tokens, test["labels"], vocab, cfg["max_len"]), batch_size=256,
                        shuffle=False, collate_fn=collate)
    test_loss, y_true, y_pred, _ = predict(model, loader, nn.CrossEntropyLoss(), DEVICE)
    m = metrics(y_true, y_pred) | {"test_loss": test_loss, "best_epoch": ckpt["epoch"]}
    (run_dir / "test_metrics.json").write_text(json.dumps(m, indent=2))
    save_confusion(m["confusion_matrix"], run_dir / "confusion_matrix.png", f"{cfg['name']} seed {cfg['seed']} (test)")

    val = json.loads((run_dir / "metrics.json").read_text())["best"]
    return {
        "model": cfg["name"], "seed": cfg["seed"], "val_macro_f1": round(val["macro_f1"], 4),
        "test_macro_f1": round(m["macro_f1"], 4), "test_accuracy": round(m["accuracy"], 4),
        **{f"test_{k}_{n}": round(m[f"{k}_{n}"], 4) for n in LABEL_NAMES for k in ("precision", "recall", "f1")},
        "best_epoch": ckpt["epoch"], "test_samples": len(y_true),
    }


def main(argv=None) -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--runs", nargs="*", help="run folder names; default: every run with a checkpoint")
    args = a.parse_args(argv)

    run_dirs = [RUNS_DIR / r for r in args.runs] if args.runs else sorted(p.parent for p in RUNS_DIR.glob("*/checkpoint.pt"))
    rows = []
    for rd in run_dirs:
        row = evaluate_run(rd)
        print(f"{rd.name}: val macroF1 {row['val_macro_f1']:.4f} | test macroF1 {row['test_macro_f1']:.4f} "
              f"acc {row['test_accuracy']:.4f}", flush=True)
        rows.append(row)

    RESULTS.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "test_results.csv", index=False)
    cols = ["val_macro_f1", "test_macro_f1", "test_accuracy", "test_f1_Negative", "test_f1_Neutral", "test_f1_Positive"]
    summary = df.groupby("model")[cols].agg(["mean", "std"]).round(4)
    summary.insert(0, "seeds", df.groupby("model").size())
    summary.to_csv(RESULTS / "test_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
