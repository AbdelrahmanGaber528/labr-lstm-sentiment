"""Upload the project to Kaggle and start / follow a GPU run.

    python kaggle/push.py push fixes     # zip code+splits -> private dataset, start the "fixes" batch on a GPU
    python kaggle/push.py status fixes   # is it running / done?
    python kaggle/push.py pull fixes     # download the outputs into kaggle_runs/<batch>/

Needs the Kaggle CLI and a token in ~/.kaggle/access_token.
"""

import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = Path(sys.executable).parent / "kaggle"
BUILD = ROOT / "kaggle" / "_build"
DATASET_SLUG = "labr-bilstm-code"
KERNEL_SLUG = "labr-bilstm-experiments"  # used by the first batches (fixes, round2)
OLD_BATCHES = {"fixes", "round2"}


def kernel_slug(batch: str) -> str:
    """One kernel per batch, so a new batch never replaces the outputs of a running one."""
    return KERNEL_SLUG if batch in OLD_BATCHES else f"labr-bilstm-{batch}".replace("_", "-")  # Kaggle turns _ into -
ACCELERATOR: dict[str, str] = {}  # P100 is retired on Kaggle; everything runs on T4
NEEDS_INTERNET = {"round2"}  # batches that download pretrained vectors
INCLUDE = ["src", "baselines", "scripts", "tests", "data/splits", "data/nltk_data", "requirements.txt"]


def kaggle(*args: str, check: bool = True) -> str:
    r = subprocess.run([str(KAGGLE), *args], capture_output=True, text=True, encoding="utf-8")
    out = (r.stdout + r.stderr).strip()
    if check and r.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{out}")
    return out


def username() -> str:
    for line in kaggle("config", "view").splitlines():
        if "username" in line:
            return line.split(":", 1)[1].strip()
    raise SystemExit("no kaggle username")


def build_dataset(user: str) -> Path:
    ds = BUILD / "dataset"
    shutil.rmtree(ds, ignore_errors=True)
    ds.mkdir(parents=True)
    with zipfile.ZipFile(ds / "proj.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for item in INCLUDE:
            p = ROOT / item
            files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts]
            for f in files:
                z.write(f, f.relative_to(ROOT).as_posix())
    meta = {"title": "LABR BiLSTM code", "id": f"{user}/{DATASET_SLUG}", "licenses": [{"name": "CC0-1.0"}]}
    (ds / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    return ds


def push(batch: str) -> None:
    user = username()
    ds = build_dataset(user)
    exists = DATASET_SLUG in kaggle("datasets", "list", "--mine", check=False)
    if exists:
        print(kaggle("datasets", "version", "-p", str(ds), "-m", f"update for {batch}", "--dir-mode", "skip"))
    else:
        print(kaggle("datasets", "create", "-p", str(ds), "--dir-mode", "skip"))
    # wait until the new dataset version is ready, otherwise the kernel may mount the old one
    for _ in range(30):
        if "ready" in kaggle("datasets", "status", f"{user}/{DATASET_SLUG}", check=False).lower():
            break
        time.sleep(10)

    kd = BUILD / "kernel"
    shutil.rmtree(kd, ignore_errors=True)
    kd.mkdir(parents=True)
    code = (ROOT / "kaggle" / "run_experiments.py").read_text(encoding="utf-8").replace('"__BATCH__"', repr(batch))
    (kd / "run_experiments.py").write_text(code, encoding="utf-8")
    meta = {
        "id": f"{user}/{kernel_slug(batch)}", "title": f"LABR BiLSTM {batch}" if batch not in OLD_BATCHES else "LABR BiLSTM experiments", "code_file": "run_experiments.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": batch in NEEDS_INTERNET,
        "dataset_sources": [f"{user}/{DATASET_SLUG}"], "competition_sources": [], "kernel_sources": [],
    }
    (kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(kaggle("kernels", "push", "-p", str(kd), "--accelerator", ACCELERATOR.get(batch, "NvidiaTeslaT4")))


def status(batch: str = "round2") -> None:
    print(kaggle("kernels", "status", f"{username()}/{kernel_slug(batch)}", check=False))


def pull(batch: str) -> None:
    dest = ROOT / "kaggle_runs" / batch
    dest.mkdir(parents=True, exist_ok=True)
    print(kaggle("kernels", "output", f"{username()}/{kernel_slug(batch)}", "-p", str(dest), "--force", check=False))
    print("saved to", dest)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "push":
        push(sys.argv[2])
    elif cmd == "pull":
        pull(sys.argv[2])
    else:
        status(sys.argv[2] if len(sys.argv) > 2 else "round2")
