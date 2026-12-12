from src.models import BiLSTM
from src.preprocessing import process_comment , tokens_to_ids , pad_or_truncate
import streamlit as st
import torch

MODEL_PATH = "data/bilstm_labr_model.pt" # put it in data folder , when download from kaggle
LABEL_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}


@st.cache_resource
def setup_pipeline(checkpoint_path: str = MODEL_PATH):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    cfg = checkpoint["config"]
    vocab = checkpoint["vocab"]

    model = BiLSTM(
        vocab_size=cfg["vocab_size"],
        hidden_layer_size=cfg["hidden_layer_size"],
        input_size=cfg["input_size"],
        output_size=cfg["output_size"],
        num_layers=cfg["num_layers"],
        dropout_rate=cfg["dropout_rate"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return {
        "model": model,
        "vocab": vocab,
        "max_length": cfg["max_length"],
        "device": device,
        "preprocess_fn": process_comment,
    }


def predict(text: str) -> dict:

    pipeline = setup_pipeline()

    model = pipeline["model"]
    vocab = pipeline["vocab"]
    max_length = pipeline["max_length"]
    device = pipeline["device"]
    preprocess_fn = pipeline["preprocess_fn"]

    tokens = preprocess_fn(comment=text, source="custom")
    ids = pad_or_truncate(tokens_to_ids(tokens, vocab), max_length)

    x = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()
        pred_id = int(torch.argmax(logits, dim=-1).item())

    return {
        "label_id": pred_id,
        "label": LABEL_NAMES[pred_id],
        "probabilities": {LABEL_NAMES[i]: round(p, 4) for i, p in enumerate(probs)},
        "tokens": tokens,
    }
