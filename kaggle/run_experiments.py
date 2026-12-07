"""Kaggle runner: unpack the project from the attached dataset and run a batch of experiments on the GPU.

Each experiment changes ONE thing compared with the one it builds on (see the "base" column),
so every gain can be explained. All selection happens on the VALIDATION set.
Outputs (results/experiments.csv, runs/*/metrics.json, curves.png, checkpoint.pt) go to /kaggle/working/out.
"""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working/proj")
OUT = Path("/kaggle/working/out")

# BATCH is replaced by kaggle/push.py before every upload.
BATCH = "__BATCH__"

EXPERIMENTS = {
    "fixes": [
        # name, note, args
        ("R0_paper", "paper settings + original bugs (no packing, negations dropped); vocab 10k -> ~1.4M params like the paper",
         "--no-packing --no-keep-negations --vocab-size 10000 --epochs 20 --patience 0"),
        ("E2_keepneg", "R0 + keep negation words",
         "--no-packing --keep-negations --vocab-size 10000 --epochs 20 --patience 0"),
        ("E3_packing", "E2 + packing (LSTM stops at the real last word)",
         "--packing --keep-negations --vocab-size 10000 --epochs 20 --patience 0"),
        ("E3b_packing_fullvocab", "E3 with the full train vocabulary (like the old code)",
         "--packing --keep-negations --epochs 20 --patience 0"),
        ("E6_classw", "E3 + balanced class weights",
         "--packing --keep-negations --vocab-size 10000 --class-weights --epochs 20 --patience 0"),
        ("E7_len200", "E3 + max length 200",
         "--packing --keep-negations --vocab-size 10000 --max-len 200 --epochs 20 --patience 0"),
        ("E9_meanmax", "E3 + mean/max pooling over all real time steps",
         "--packing --keep-negations --vocab-size 10000 --pooling mean_max --epochs 20 --patience 0"),
        ("E_custom", "E3 with the custom preprocessing (normalization + ISRI stemming)",
         "--mode custom --packing --keep-negations --vocab-size 10000 --epochs 20 --patience 0"),
    ],
    # round 2: (a) how big is seed noise?  (b) stack the winners  (c) pretrained Arabic fastText
    "round2": [
        ("E3_packing_s1", "E3 again, seed 1 (noise check)",
         "--seed 1 --packing --keep-negations --vocab-size 10000 --epochs 20 --patience 0"),
        ("E3_packing_s2", "E3 again, seed 2 (noise check)",
         "--seed 2 --packing --keep-negations --vocab-size 10000 --epochs 20 --patience 0"),
        ("C1_custom_meanmax", "E_custom + mean/max pooling",
         "--mode custom --packing --keep-negations --vocab-size 10000 --pooling mean_max --epochs 20 --patience 0"),
        ("C2_custom_meanmax_len200", "C1 + max length 200",
         "--mode custom --packing --keep-negations --vocab-size 10000 --pooling mean_max --max-len 200 --epochs 20 --patience 0"),
        ("C2_s1", "C2 again, seed 1", "--seed 1 --mode custom --packing --keep-negations --vocab-size 10000 --pooling mean_max --max-len 200 --epochs 20 --patience 0"),
        ("C2_s2", "C2 again, seed 2", "--seed 2 --mode custom --packing --keep-negations --vocab-size 10000 --pooling mean_max --max-len 200 --epochs 20 --patience 0"),
        ("E8_fasttext", "E3 + fastText Arabic 300d (random-init twin is E8_random300); paper mode, no stemming so words match",
         "--packing --keep-negations --vocab-size 10000 --embed-dim 300 --pretrained __FASTTEXT__ --epochs 20 --patience 0"),
        ("E8_random300", "E3 with a random 300d embedding (fair twin of E8_fasttext)",
         "--packing --keep-negations --vocab-size 10000 --embed-dim 300 --epochs 20 --patience 0"),
    ],
    # round2 without fastText (the internet-enabled run never started on Kaggle)
    "round2b": [],  # filled below from round2
    # round 3: subwords. 28.7% of val words are <UNK> with a 10k word vocab. One change per run vs E3.
    # 1 word = ~1.5 pieces, so max-len 150 pieces covers about the same text as 100 words (11.7% cut vs ~11%).
    "subword": [
        ("N1_norm", "E3 + letter normalization only (no stemming); stopwords removed before normalizing",
         "--mode norm --packing --keep-negations --vocab-size 10000 --epochs 20 --patience 0"),
        ("S1_spm8k", "E3 with SentencePiece unigram 8k pieces instead of words (paper cleaning)",
         "--mode paper --subword 8000 --max-len 150 --packing --keep-negations --epochs 20 --patience 0"),
        ("S2_norm_spm8k", "N1 + SentencePiece 8k",
         "--mode norm --subword 8000 --max-len 150 --packing --keep-negations --epochs 20 --patience 0"),
        ("S3_norm_spm16k", "S2 with 16k pieces",
         "--mode norm --subword 16000 --max-len 150 --packing --keep-negations --epochs 20 --patience 0"),
        ("S4_norm_spm8k_meanmax", "S2 + mean/max pooling",
         "--mode norm --subword 8000 --max-len 150 --packing --keep-negations --pooling mean_max --epochs 20 --patience 0"),
        ("S5_norm_bpe8k", "S2 with BPE instead of unigram",
         "--mode norm --subword 8000 --subword-type bpe --max-len 150 --packing --keep-negations --epochs 20 --patience 0"),
    ],
}

EXPERIMENTS["round2b"] = [e for e in EXPERIMENTS["round2"] if "__FASTTEXT__" not in e[2] and e[0] != "E8_random300"]

# FINAL: the models the report compares, 3 seeds each, then the TEST set once (src/evaluate_test.py).
# Split in two kernels because the account runs at most two GPU sessions at a time.
FINAL_MODELS = {
    "final_a": [
        ("R0_paper", "paper settings, first implementation (no packing, negations dropped)",
         "--no-packing --no-keep-negations --vocab-size 10000 --epochs 20 --patience 0"),
        ("E3_paper_fixed", "paper model implemented correctly (negations kept, packing)",
         "--packing --keep-negations --vocab-size 10000 --epochs 20 --patience 0"),
    ],
    "final_b": [
        ("C2_custom_meanmax_len200", "improved: stemming + mean/max pooling + max length 200",
         "--mode custom --packing --keep-negations --vocab-size 10000 --pooling mean_max --max-len 200 --epochs 20 --patience 0"),
        ("S4_norm_spm8k_meanmax", "improved: SentencePiece 8k + mean/max pooling",
         "--mode norm --subword 8000 --max-len 150 --packing --keep-negations --pooling mean_max --epochs 20 --patience 0"),
    ],
}
SEEDS = [42, 1, 2]
for batch, models in FINAL_MODELS.items():
    EXPERIMENTS[batch] = [(n, f"{note}; seed {s}", f"--seed {s} {args}") for n, note, args in models for s in SEEDS]
TEST_BATCHES = {"final_a": True, "final_b": False}  # value: also run the baselines on test

FASTTEXT_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ar.300.vec.gz"
FASTTEXT = Path("/kaggle/working/cc.ar.300.vec.gz")


def get_fasttext() -> bool:
    if FASTTEXT.exists():
        return True
    r = subprocess.run(["wget", "-q", "-O", str(FASTTEXT), FASTTEXT_URL])
    ok = r.returncode == 0 and FASTTEXT.stat().st_size > 1e8
    print("fastText download", "ok" if ok else "FAILED", flush=True)
    return ok


def unpack() -> None:
    src = Path("/kaggle/input")
    zips = list(src.rglob("proj.zip"))
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(WORK)
    else:  # Kaggle already extracted the zip into a folder
        train_py = next(src.rglob("src/train.py"))
        shutil.copytree(train_py.parents[1], WORK, dirs_exist_ok=True)
    print("project at", WORK, "->", sorted(p.name for p in WORK.iterdir()))


def main() -> None:
    unpack()
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-c", "import torch;print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"], check=True)
    for name, note, args in EXPERIMENTS[BATCH]:
        if "__FASTTEXT__" in args:
            if not get_fasttext():
                print(f"!!! skip {name}: no fastText file", flush=True)
                continue
            args = args.replace("__FASTTEXT__", str(FASTTEXT))
        cmd = [sys.executable, "-u", "-m", "src.train", "--name", name, "--note", note, *args.split()]
        print("\n=== RUN", " ".join(cmd[3:]), flush=True)
        r = subprocess.run(cmd, cwd=WORK, env=os.environ | {"PYTHONIOENCODING": "utf-8"})
        if r.returncode != 0:
            print(f"!!! {name} failed with code {r.returncode}", flush=True)
        # copy after every run, so a timeout still leaves results
        for d in ["results", "runs"]:
            if (WORK / d).exists():
                shutil.copytree(WORK / d, OUT / d, dirs_exist_ok=True)

    # final batches only: the test set, once, after training (see src/evaluate_test.py).
    # Note: for the reported results this step was run locally on the downloaded checkpoints instead,
    # with the SentencePiece model from the Kaggle run (validation scores reproduced exactly first).
    if BATCH in TEST_BATCHES:
        steps = [[sys.executable, "-u", "-m", "src.evaluate_test"]]
        if TEST_BATCHES[BATCH]:
            steps.append([sys.executable, "-u", "baselines/run_baselines.py", "--test"])
        for cmd in steps:
            print("\n=== TEST", " ".join(cmd[2:]), flush=True)
            r = subprocess.run(cmd, cwd=WORK, env=os.environ | {"PYTHONIOENCODING": "utf-8"})
            if r.returncode != 0:
                print(f"!!! {cmd[-1]} failed with code {r.returncode}", flush=True)
        for d in ["results", "runs"]:
            shutil.copytree(WORK / d, OUT / d, dirs_exist_ok=True)
    print("\nDONE")


if __name__ == "__main__":
    main()
