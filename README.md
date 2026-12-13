# LABR Arabic Book Review Sentiment Classifier

A PyTorch BiLSTM that classifies Arabic book reviews into three classes: negative, neutral and positive. The project re-implements a published BiLSTM sentiment model (originally built for Indonesian e-commerce reviews), applies it to the LABR dataset, and compares the paper's preprocessing with a custom Arabic preprocessing pipeline. It includes a Streamlit web app, a `predict()` function that can be called from any script, and the experiment log and report.

Report Link : https://docs.google.com/document/d/1dRs8nkwqMQ_78YPmgNIg3QcdFcb3TgI6zWY10oe6A2k/edit?usp=sharing

## Contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Installation](#installation)
- [Trained model checkpoint](#trained-model-checkpoint)
- [Usage](#usage)
  - [Option 1: Streamlit web app](#option-1-streamlit-web-app)
  - [Option 2: Python script or REPL](#option-2-python-script-or-repl)
  - [Option 3: Kaggle notebook](#option-3-kaggle-notebook)
  - [Option 4: Cloud Demo](#option-4-deployment-demo)
- [Quick test](#quick-test)
- [How prediction works](#how-prediction-works)
- [Model and training configuration](#model-and-training-configuration)
- [Results](#results)
- [Project structure](#project-structure)
- [Report and experiment log](#report-and-experiment-log)
- [References](#references)

## Overview

| Item | Details |
| --- | --- |
| Task | Three-class sentiment classification of Arabic book reviews |
| Dataset | LABR, 63,257 reviews with 1 to 5 star ratings |
| Labels | 0 = Negative (1 and 2 stars), 1 = Neutral (3 stars), 2 = Positive (4 and 5 stars) |
| Model | Embedding layer, bidirectional LSTM, linear classifier |
| Framework | PyTorch |
| Interface | Streamlit web app and a Python `predict()` function |

The model shipped for prediction is run 7 in the experiment log. It uses the custom preprocessing pipeline and reaches 0.67 test accuracy and 0.55 macro-F1. Neutral reviews are the hardest class (see [Results](#results)).

## Requirements

### System

- Python 3.9 or newer
- About 2 GB of free disk space for the packages and the model
- A CPU is enough for prediction. A GPU is used automatically when PyTorch detects one, and is recommended only for training.

### Python packages

| Package | Used for |
| --- | --- |
| `torch` | Model definition, training and inference |
| `streamlit` | Web interface |
| `nltk` | Text preprocessing and stopwords |
| `numpy`, `pandas` | Data handling (training and analysis) |
| `scikit-learn` | Metrics such as precision, recall and F1 (training and analysis) |
| `matplotlib` | Plots (training and analysis) |

Install everything with the `requirements.txt` file in the project root. If it differs from the table above, the file is the source of truth.

### NLTK data

The preprocessing uses NLTK stopwords. Download them once after installing the packages:

```bash
python -c "import nltk; nltk.download('stopwords')"
```

## Installation

1. Clone the repository and enter the project folder.

   ```bash
   git clone <repository-url>
   cd labr-lstm-sentiment
   ```

2. Create and activate a virtual environment.

   ```bash
   python -m venv .venv

   # Linux and macOS
   source .venv/bin/activate

   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   ```

3. Install the dependencies.

   ```bash
   pip install -r requirements.txt
   ```

4. Download the NLTK stopwords (see [NLTK data](#nltk-data)).

5. Place the trained model in the `data` folder (see the next section).

## Trained model checkpoint

The app and the `predict()` function load the trained model from:

```
data/bilstm_labr_model.pt
```

This file is produced by the training notebook on Kaggle. To get it:

1. Run the notebook (see [Option 3: Kaggle notebook](#option-3-kaggle-notebook)), or open the saved version of the notebook that already contains the output.
2. Download `bilstm_labr_model.pt` from the notebook's output files (`/kaggle/working`).
3. Copy it to the `data` folder of the project.

The checkpoint is a single PyTorch file with three entries:

| Key | Content |
| --- | --- |
| `model_state_dict` | Trained weights |
| `vocab` | Word to index mapping built from the training split |
| `config` | `vocab_size`, `input_size` (embedding size), `hidden_layer_size`, `num_layers`, `output_size`, `dropout_rate`, `max_length` |

The vocabulary belongs to the checkpoint. Always use the vocabulary and the preprocessing that the model was trained with.

## Usage

Run every command from the project root, so that `main.py` and the `src` package can be imported.

### Option 1: Streamlit web app

Start the app:

```bash
streamlit run app.py
```

If the `streamlit` command is not found, run it through Python:

```bash
python -m streamlit run app.py
```

The app opens at `http://localhost:8501`. Useful options:

```bash
# Use another port
streamlit run app.py --server.port 8502

# Start without opening a browser window (servers, containers)
streamlit run app.py --server.headless true
```

Using the app:

1. Click one of the three sample buttons (negative, neutral, positive), or type or paste an Arabic book review into the text box.
2. Click **Analyze Review**.
3. Read the predicted label with its confidence, the probability of each class, and, under **View Preprocessed Tokens**, the tokens the model received.

### Option 2: Python script or REPL

The `predict` function in `main.py` runs the full pipeline: preprocessing, vocabulary lookup, padding, the model and softmax.

```python
from main import predict

result = predict("رواية رائعة وممتعة للغاية، أنصح بقراءتها بشدة!")

print(result["label"])
print(result["probabilities"])
```

The function returns a dictionary:

| Field | Type | Meaning |
| --- | --- | --- |
| `label_id` | int | 0 for Negative, 1 for Neutral, 2 for Positive |
| `label` | str | `"Negative"`, `"Neutral"` or `"Positive"` |
| `probabilities` | dict | Probability of each class, rounded to four decimals |
| `tokens` | list of str | Tokens after preprocessing |

The model loads once on the first call and is reused afterwards.

To classify many reviews, for example one per line in a text file:

```python
from main import predict

with open("reviews.txt", encoding="utf-8") as f:
    for line in f:
        review = line.strip()
        if review:
            result = predict(review)
            print(result["label"], result["probabilities"], sep="\t")
```

Notes:

- `main.py` uses Streamlit's caching decorator, so running it outside `streamlit run` may print a harmless Streamlit warning about a missing runtime. Predictions are not affected.
- Save script files as UTF-8 so that Arabic text is read correctly.

### Option 3: Kaggle notebook

Use the Kaggle notebook to train or reproduce the experiments, to produce the model checkpoint, and to test predictions without installing anything locally.

Notebook: `sentiment-analysis-labr-dl-kaggle.ipynb`

1. Upload the notebook on kaggle.
2. In the notebook settings, choose a GPU accelerator for training. Turn **Internet** on if you need to clone the repository or install packages.
3. Add the LABR dataset as a notebook input (Add Data), so that the review file is available under `/kaggle/input`.
4. Run all cells in order. Training runs for 20 epochs.
5. When training ends, the checkpoint `bilstm_labr_model.pt` is written to `/kaggle/working`. Download it from the output files.

### Option 4: Deployment Demo
link to demo : https://book-reviews-sentiment-analysis.streamlit.app/

## Quick test

After installation, check that everything works with the three sample reviews used by the app:

```python
from main import predict

samples = {
    "negative": "الكتاب ممل جداً والأسلوب ضعيف ولم أستطع إكماله.",
    "neutral": "الكتاب متوسط , ليس بالسئ ولا المذهل",
    "positive": "رواية رائعة وممتعة للغاية، أنصح بقراءتها بشدة!",
}

for expected, text in samples.items():
    result = predict(text)
    print(f"expected={expected:<9} predicted={result['label']:<9} {result['probabilities']}")
```

## How prediction works

```
review text
  -> preprocessing (same pipeline as training)
  -> tokens
  -> token ids (vocabulary lookup, unknown words mapped to the unknown token)
  -> pad or truncate to 100 tokens
  -> Embedding -> BiLSTM -> Linear
  -> softmax
  -> label and class probabilities
```

Two preprocessing pipelines exist in the project:

| Pipeline | Description | Vocabulary size |
| --- | --- | --- |
| `EXACT_PAPER` | The steps of the original paper: lowercasing, removal of URLs, HTML, punctuation, symbols, numbers and emojis, tokenization, stopword removal | 214,241 |
| `CUSTOM` | The paper's steps plus stemming, character normalization and repeated-character handling | 28,962 |

The preprocessing used at prediction time must match the one used to train the checkpoint. The shipped checkpoint was trained with the `CUSTOM` pipeline.

## Model and training configuration

Settings shared by all runs:

| Setting | Value |
| --- | --- |
| Model | Bidirectional LSTM |
| Output size | 3 classes |
| Maximum length | 110 tokens |
| Epochs | 20 |
| Random seed | 42 |
| Loss function | CrossEntropyLoss (class weights in some runs) |
| Optimizer | Adam or AdamW |
| Batch size | 32  |

Settings of the deployed model (run 7):

| Setting | Value |
| --- | --- |
| Preprocessing | CUSTOM |
| Embedding size | 128 |
| Hidden size | 64 |
| Number of layers | 2 |
| Dropout | 0.5 |
| Learning rate | 0.0005 |
| Class weights | Yes |
| Vocabulary size | 28,962 |

## Results

Test set: 6,023 reviews (789 negative, 1,171 neutral, 4,063 positive).

| Model | Accuracy | F1 negative | F1 neutral | F1 positive | Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| Always predict positive | 0.675 | 0.00 | 0.00 | 0.81 | 0.27 |
| Baseline, paper preprocessing and settings (run 0) | 0.70 | 0.40 | 0.26 | 0.83 | 0.50 |
| Deployed model (run 7) | 0.67 | 0.49 | 0.36 | 0.80 | 0.55 |

Points to keep in mind:

- LABR is imbalanced: about 68% of the reviews are positive. Accuracy alone is therefore misleading, and macro-F1 and per-class F1 are the main metrics.
- The deployed model has a lower accuracy than the baseline, but it finds more negative and neutral reviews.
- Neutral reviews remain the hardest class.
- The original paper reports 98.87% accuracy on a nearly balanced Indonesian dataset. The results are not directly comparable. The report explains the differences.

## Project structure

```
labr-lstm-sentiment/
  app.py                    Streamlit web interface
  main.py                   Model loading and the predict() function
  requirements.txt          Python dependencies
  src/
    models.py               BiLSTM model definition
    dataset.py              dataset class setup
    training.py             training loop function
    evaluation.py           evaluation function for epochs
    custom_preprocessing.py our custom preprocssing for arabic comments
    paper_preprocessing.py  paper preprocessing steps
    preprocessing.py        Text cleaning, tokenization, vocabulary lookup, padding
  data/
    splits/
    raw/
    bilstm_labr_model.pt    Trained checkpoint (download, see above)
  report/
    Experiments.xlsx        Log of all experiments
    report.pdf
    assets/                 Figures used in the report
```

## Report and experiment log

- `report/Experiments.xlsx` lists every run: preprocessing, embedding size, hidden size, layers, learning rate, dropout, class weighting, training loss, and validation and test metrics.
- `report/assets/` holds the figures (loss curves, confusion matrices and screenshots of the app).

## References

- Aly, M. and Atiya, A. (2013). LABR: A Large Scale Arabic Book Reviews Dataset. Proceedings of the 51st Annual Meeting of the Association for Computational Linguistics (Short Papers), pp. 494-498.
- Original paper implementation: https://github.com/LidiaNatasyah/pba2026-Kelompok11
- Indonesian e-commerce sentiment dataset used by the paper: Hugging Face repository `AIbnuHibban/e-commerce-sentiment-bahasa-indonesia`.
- LABR dataset : https://www.kaggle.com/datasets/ahmedashrafahmed/labr-dataset
