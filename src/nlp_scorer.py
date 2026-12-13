from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

EN_MODEL_NAME = "ProsusAI/finbert"
TR_MODEL_NAME = "savasy/bert-base-turkish-sentiment-cased"


def score_texts(texts: list[str], model_name: str, batch_size: int = 32) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Model yukleniyor: {model_name} (Cihaz: {device})")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.eval()

    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    pos_idx = next((i for i, lbl in id2label.items() if "pos" in lbl), None)
    neg_idx = next((i for i, lbl in id2label.items() if "neg" in lbl), None)

    if pos_idx is None or neg_idx is None:
        raise ValueError(f"Beklenmeyen etiket yapisi ({model_name}): {id2label}")

    pos_scores, neg_scores = [], []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        pos_scores.extend(probs[:, pos_idx].tolist())
        neg_scores.extend(probs[:, neg_idx].tolist())

    pos_arr = np.array(pos_scores, dtype=np.float32)
    neg_arr = np.array(neg_scores, dtype=np.float32)
    net_arr = pos_arr - neg_arr

    return pd.DataFrame({
        "pos_prob": np.round(pos_arr, 4),
        "neg_prob": np.round(neg_arr, 4),
        "net_sentiment": np.round(net_arr, 4)
    })


def run_nlp_scoring():
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv("data/raw/news_raw.csv")
    df = df[df["effective_date"] >= "2021-01-18"].copy().reset_index(drop=True)

    en_mask = df["lang"] == "EN"
    tr_mask = df["lang"] == "TR"

    en_scores = score_texts(df.loc[en_mask, "title"].astype(str).tolist(), EN_MODEL_NAME)
    tr_scores = score_texts(df.loc[tr_mask, "title"].astype(str).tolist(), TR_MODEL_NAME)

    for col in ["pos_prob", "neg_prob", "net_sentiment"]:
        df.loc[en_mask, col] = en_scores[col].values
        df.loc[tr_mask, col] = tr_scores[col].values

    out_path = "data/processed/news_scored.csv"
    df.to_csv(out_path, index=False)

    print(f"\nSkorlanan toplam haber: {len(df)} -> {out_path}")
    print("\nDil bazli ortalama net duygu skoru:")
    print(df.groupby("lang")["net_sentiment"].agg(["count", "mean", "std"]).to_string())

    print("\nSembol bazli ortalama net duygu skoru:")
    print(df.groupby("symbol")["net_sentiment"].agg(["count", "mean"]).to_string())

    print("\nOrnek skorlanmis basliklar:")
    sample_cols = ["symbol", "lang", "effective_date", "net_sentiment", "title"]
    print(df[sample_cols].tail(8).to_string(index=False))


if __name__ == "__main__":
    run_nlp_scoring()
