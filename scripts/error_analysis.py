"""Export misclassified LABR validation reviews for a saved training run."""

import argparse
import csv
from pathlib import Path
import sys

from sklearn.metrics import confusion_matrix
import torch
from torch.utils.data import DataLoader

# Resolve local imports when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import LABEL_NAMES, ReviewDataset, load_splits, make_collate
from src.model import BiLSTMClassifier
from src.text import preprocess


ERROR_FIELDS = (
    "review", "true_label", "predicted_label", "prob_neg", "prob_neu",
    "prob_pos", "length", "token_count",
)


@torch.inference_mode()
def analyze_run(run_dir):
    checkpoint = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    vocab = checkpoint["vocab"]
    max_len = config["max_len"]
    packing = config["packing"]
    _, val, _ = load_splits(dedup=config["dedup"])
    reviews = val["review"].tolist()
    tokens = [
        preprocess(review, mode=config["mode"], keep_negations=config["keep_negations"])
        for review in reviews
    ]
    dataset = ReviewDataset(tokens, val["label"], vocab, max_len)
    # Unpacked runs need the same fixed width they saw during training.
    collate = make_collate(fixed_len=None if packing else max_len)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate)
    model = BiLSTMClassifier(
        vocab_size=len(vocab), embed_dim=config["embed_dim"], hidden_size=config["hidden"],
        num_layers=config["layers"], dropout=config["dropout"], packing=packing,
        spatial_dropout=config["spatial_dropout"], pooling=config["pooling"],
    )
    # The saved weights already include the learned or pretrained embeddings.
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    output = PROJECT_ROOT / "results" / f"{run_dir.name}_val_errors.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    true_labels, predicted_labels = [], []
    offset = 0
    mistakes = 0
    # The BOM lets spreadsheet apps recognize the Arabic text as UTF-8.
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=ERROR_FIELDS)
        writer.writeheader()
        for ids, lengths, labels in loader:
            probabilities = model(ids, lengths).softmax(dim=1)
            predictions = probabilities.argmax(dim=1)
            true_labels.extend(labels.tolist())
            predicted_labels.extend(predictions.tolist())
            for index in (predictions != labels).nonzero(as_tuple=True)[0].tolist():
                prob_neg, prob_neu, prob_pos = probabilities[index].tolist()
                writer.writerow({
                    "review": reviews[offset + index],
                    "true_label": LABEL_NAMES[int(labels[index])],
                    "predicted_label": LABEL_NAMES[int(predictions[index])],
                    "prob_neg": prob_neg,
                    "prob_neu": prob_neu,
                    "prob_pos": prob_pos,
                    "length": int(lengths[index]),
                    "token_count": len(tokens[offset + index]),
                })
                mistakes += 1
            offset += len(labels)

    print(f"Confusion matrix (rows: true, columns: predicted; order: {', '.join(LABEL_NAMES)})")
    print(confusion_matrix(true_labels, predicted_labels, labels=range(len(LABEL_NAMES))))
    print(f"Wrote {mistakes:,} misclassified validation reviews to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="run folder containing checkpoint.pt")
    args = parser.parse_args()
    run_dir = args.run.resolve()
    if not (run_dir / "checkpoint.pt").is_file():
        parser.error(f"checkpoint.pt not found in {run_dir}")
    torch.set_num_threads(2)
    analyze_run(run_dir)


if __name__ == "__main__":
    main()
