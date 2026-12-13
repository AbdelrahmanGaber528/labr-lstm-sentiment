# LABR Sentiment Analysis with a BiLSTM

Re-implementation of the BiLSTM from *Benchmarking LightGBM and BiLSTM for Sentiment Analysis on
Indonesian E-Commerce Reviews* (arXiv:2605.01322) on **LABR**, a dataset of Arabic book reviews.
Task: 3-class sentiment (Negative 1–2 stars, Neutral 3 stars, Positive 4–5 stars).

**Dataset:** https://www.kaggle.com/datasets/ahmedashrafahmed/labr-dataset
The fixed train / validation / test splits we use are in `data/splits/`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt