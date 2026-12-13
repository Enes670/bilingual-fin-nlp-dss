import numpy as np
import pandas as pd

INITIAL_CAPITAL = 100_000.0
TX_COST = 0.001

def max_drawdown(s):
    return float(((s / s.cummax()) - 1.0).min() * 100.0)

def stats(ret, name):
    eq = INITIAL_CAPITAL * np.exp(ret.cumsum())
    tot = ((eq.iloc[-1] / INITIAL_CAPITAL) - 1.0) * 100.0
    ann = ((eq.iloc[-1] / INITIAL_CAPITAL) ** (252 / max(len(ret), 1)) - 1.0) * 100.0
    sh = (ret.mean() / (ret.std() + 1e-8)) * np.sqrt(252)
    return {"Strateji": name, "Son_TL": round(float(eq.iloc[-1]), 2), "Getiri_%": round(float(tot), 2), "Yillik_%": round(float(ann), 2), "Sharpe": round(float(sh), 2), "MaxDD_%": round(max_drawdown(eq), 2)}

def main():
    df = pd.read_csv("data/processed/walk_forward_predictions.csv")
    panel = pd.read_csv("data/processed/panel_dataset.csv")
    news = pd.read_csv("data/processed/news_scored.csv")
    df = df.merge(panel[["Date", "symbol", "stock_tr_sent", "stock_en_sent"]], on=["Date", "symbol"], how="left").sort_values(["symbol", "Date"])
    bh = df.groupby("Date")["actual_next_return"].mean()
    df["sb"] = (df["pred_baseline"] > 0).astype(float)
    df["rb"] = df["sb"] * df["actual_next_return"] - TX_COST * df.groupby("symbol")["sb"].diff().abs().fillna(df["sb"])
    df["sh"] = np.where(df["pred_multimodal"] > 0, np.clip(df["pred_multimodal"] / 0.015, 0, 1), 0.0)
    df["rh"] = df["sh"] * df["actual_next_return"] - TX_COST * df.groupby("symbol")["sh"].diff().abs().fillna(df["sh"])
    summary = pd.DataFrame([stats(bh, "Al_Tut"), stats(df.groupby("Date")["rb"].mean(), "Baseline_Fiyat"), stats(df.groupby("Date")["rh"].mean(), "Hibrit_TR_EN_NLP")])
    print("=== SANAL PORTFOY (100.000 TL) ===\n", summary.to_string(index=False))
    lat = df[df["Date"] == df["Date"].max()][["symbol", "Close", "pred_multimodal", "sh", "stock_tr_sent", "stock_en_sent"]]
    print("\n=== SON GUN SINYALLERI ===\n", lat.to_string(index=False))
    print("\n=== SON HABERLER ===\n", news.sort_values("effective_date", ascending=False).head(5)[["effective_date", "symbol", "lang", "net_sentiment", "title"]].to_string(index=False))
    summary.to_csv("data/processed/portfolio_summary.csv", index=False)

if __name__ == "__main__":
    main()
