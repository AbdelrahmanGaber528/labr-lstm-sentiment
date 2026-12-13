"""Charts for the report and the slides, built from the result CSVs (no numbers typed by hand).

    .venv/Scripts/python.exe deliverables/make_figures.py

Writes deliverables/figures/*.png. Test charts are skipped until results/test_summary.csv exists.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIG = ROOT / "deliverables" / "figures"
RES = ROOT / "results"
FINAL = ROOT / "deliverables" / "final_runs"  # Kaggle outputs of final_a + final_b

NAVY, GRAY, ACCENT, LIGHT = "#1F3A5F", "#9AA5B1", "#C8553D", "#E6E9EE"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def dataset_chart() -> None:
    from src.data import load_splits

    names = ["Negative (1–2 stars)", "Neutral (3 stars)", "Positive (4–5 stars)"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    splits = dict(zip(["Train", "Validation", "Test"], load_splits(dedup=True)))
    left = {k: 0 for k in splits}
    colors = [ACCENT, GRAY, NAVY]
    for c, (lab, col) in enumerate(zip(names, colors)):
        vals = [(d["label"] == c).mean() * 100 for d in splits.values()]
        ax.barh(list(splits), vals, left=[left[k] for k in splits], color=col, label=lab)
        for i, (k, v) in enumerate(zip(splits, vals)):
            ax.text(left[k] + v / 2, i, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=10)
            left[k] += v
    ax.set_yticks(range(3), [f"{k}\n({len(d):,})" for k, d in splits.items()])
    ax.invert_yaxis()
    ax.set_xlim(0, 100), ax.set_xlabel("share of reviews (%)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "dataset_distribution.png", dpi=200)
    plt.close(fig)


def validation_progression() -> None:
    k = RES / "kaggle"
    runs = pd.concat([pd.read_csv(k / f) for f in ["fixes_experiments.csv", "round2b_experiments.csv", "subword_experiments.csv"]])
    runs = runs[runs["seed"] == 42].set_index("name")["val_macro_f1"]
    base = pd.read_csv(RES / "baselines_val.csv").set_index("model")["macro_f1"]
    steps = [
        ("Majority class (baseline)", base["majority"], GRAY),
        ("MLP on mean embeddings (baseline)", base["mlp"], GRAY),
        ("R0  Paper settings, first implementation", runs["R0_paper"], NAVY),
        ("E2  + keep negation words", runs["E2_keepneg"], NAVY),
        ("E3  + packed sequences", runs["E3_packing"], NAVY),
        ("E9  + mean/max pooling", runs["E9_meanmax"], NAVY),
        ("E_custom  E3 + normalization & stemming", runs["E_custom"], NAVY),
        ("C2  stemming + mean/max + length 200", runs["C2_custom_meanmax_len200"], NAVY),
        ("S4  SentencePiece 8k + mean/max", runs["S4_norm_spm8k_meanmax"], NAVY),
        ("TF-IDF + Logistic Regression (baseline)", base["tfidf_logistic_regression"], ACCENT),
    ]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    y = range(len(steps))
    ax.barh(list(y), [s[1] for s in steps], color=[s[2] for s in steps], height=0.62)
    for i, (_, v, _) in enumerate(steps):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=10)
    ax.set_yticks(list(y), [s[0] for s in steps])
    ax.invert_yaxis()
    ax.set_xlim(0.2, 0.62), ax.set_xlabel("validation macro-F1 (seed 42)")
    fig.tight_layout()
    fig.savefig(FIG / "validation_progression.png", dpi=200)
    plt.close(fig)


LABELS = {
    "R0_paper": "Paper model\nfirst impl. (R0)",
    "E3_paper_fixed": "Paper model\ncorrected (E3)",
    "C2_custom_meanmax_len200": "C2: stemming\n+ mean/max",
    "S4_norm_spm8k_meanmax": "S4: sub-words\n+ mean/max\n(selected on val)",
}


def test_charts() -> None:
    summ = FINAL / "test_summary.csv"
    if not summ.exists():
        print("no final test results yet, skipping test charts")
        return
    s = pd.read_csv(summ, header=[0, 1], index_col=0)
    base = pd.read_csv(FINAL / "baselines_test.csv").set_index("model")
    rows = [(LABELS[m], s.loc[m, ("test_macro_f1", "mean")], s.loc[m, ("test_macro_f1", "std")], NAVY) for m in LABELS if m in s.index]
    rows.append(("TF-IDF + LR\n(baseline)", base.loc["tfidf_logistic_regression", "macro_f1"], 0, ACCENT))
    rows.append(("MLP\n(baseline)", base.loc["mlp", "macro_f1"], 0, GRAY))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = range(len(rows))
    ax.bar(list(x), [r[1] for r in rows], color=[r[3] for r in rows], width=0.6)
    seeded = [i for i, r in enumerate(rows) if r[2] > 0]
    ax.errorbar(seeded, [rows[i][1] for i in seeded], yerr=[rows[i][2] for i in seeded], fmt="none", ecolor="black", capsize=4)
    for i, r in enumerate(rows):
        ax.text(i, r[1] + r[2] + 0.008, f"{r[1]:.3f}", ha="center", fontsize=10)
    ax.set_xticks(list(x), [r[0] for r in rows], fontsize=10)
    ax.set_ylim(0.4, 0.62), ax.set_ylabel("test macro-F1")
    fig.tight_layout()
    fig.savefig(FIG / "test_macro_f1.png", dpi=200)
    plt.close(fig)

    # confusion matrices (seed 42) and curves for the paper model and the best improved model
    for run in sorted((FINAL / "runs").glob("*_s42")):
        for f in ["confusion_matrix.png", "curves.png"]:
            if (run / f).exists():
                (FIG / f"{run.name}_{f}").write_bytes((run / f).read_bytes())
    print("test charts written")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    dataset_chart()
    validation_progression()
    test_charts()
    print(sorted(p.name for p in FIG.glob("*.png")))
