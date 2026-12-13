from pathlib import Path
import numpy as np
import pandas as pd

STOCKS = ["BIMAS", "THYAO", "TUPRS", "AKBNK", "ASELS", "KCHOL"]


def aggregate_daily_news(news_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grouped = (
        news_df.groupby(["symbol", "effective_date", "lang"], as_index=False)
        .agg(
            sent_mean=("net_sentiment", "mean"),
            news_count=("net_sentiment", "count")
        )
    )

    pivoted = grouped.pivot(
        index=["symbol", "effective_date"],
        columns="lang",
        values=["sent_mean", "news_count"]
    )
    pivoted.columns = [f"{lang.lower()}_{metric}" for metric, lang in pivoted.columns]
    pivoted = pivoted.reset_index().fillna(0.0)

    for col in ["tr_sent_mean", "en_sent_mean", "tr_news_count", "en_news_count"]:
        if col not in pivoted.columns:
            pivoted[col] = 0.0

    macro_news = pivoted[pivoted["symbol"] == "MACRO"].drop(columns=["symbol"]).rename(
        columns={
            "tr_sent_mean": "macro_tr_sent",
            "en_sent_mean": "macro_en_sent",
            "tr_news_count": "macro_tr_count",
            "en_news_count": "macro_en_count"
        }
    )

    stock_news = pivoted[pivoted["symbol"] != "MACRO"].rename(
        columns={
            "tr_sent_mean": "stock_tr_sent",
            "en_sent_mean": "stock_en_sent",
            "tr_news_count": "stock_tr_count",
            "en_news_count": "stock_en_count"
        }
    )
    return stock_news, macro_news


def build_panel_dataset():
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    news_df = pd.read_csv("data/processed/news_scored.csv")
    stock_news, macro_news = aggregate_daily_news(news_df)

    xu100 = pd.read_csv("data/raw/XU100_market.csv", index_col=0, parse_dates=True)
    xu100_feat = pd.DataFrame({
        "Date": xu100.index.strftime("%Y-%m-%d"),
        "xu100_ret_lag1": xu100["log_return"].shift(1).values
    })

    frames = []
    for sym in STOCKS:
        df = pd.read_csv(f"data/raw/{sym}_market.csv", index_col=0, parse_dates=True)
        df = df.sort_index()
        date_strs = df.index.strftime("%Y-%m-%d")
        df = df.reset_index(drop=True)

        # Yalnizca gecmis verilere dayali teknik gostergeler (Siziintisiz)
        df["ret_lag1"] = df["log_return"].shift(1)
        df["ret_lag2"] = df["log_return"].shift(2)
        df["ret_lag5"] = df["log_return"].shift(5)
        df["ma5_ratio"] = (df["Close"] / df["Close"].rolling(5).mean()) - 1.0
        df["ma20_ratio"] = (df["Close"] / df["Close"].rolling(20).mean()) - 1.0
        df["Date"] = date_strs
        df["symbol"] = sym

        df = df.merge(xu100_feat, on="Date", how="left")

        sym_news = stock_news[stock_news["symbol"] == sym].drop(columns=["symbol"])
        df = df.merge(sym_news, left_on="Date", right_on="effective_date", how="left").drop(
            columns=["effective_date"], errors="ignore"
        )
        df = df.merge(macro_news, left_on="Date", right_on="effective_date", how="left").drop(
            columns=["effective_date"], errors="ignore"
        )

        nlp_cols = [
            "stock_tr_sent", "stock_en_sent", "stock_tr_count", "stock_en_count",
            "macro_tr_sent", "macro_en_sent", "macro_tr_count", "macro_en_count"
        ]
        df[nlp_cols] = df[nlp_cols].fillna(0.0)

        # Nedensel (causal) 3 gunluk duygu ivmesi
        df["stock_tr_sent_ewm3"] = df["stock_tr_sent"].ewm(span=3, adjust=False).mean()
        df["stock_en_sent_ewm3"] = df["stock_en_sent"].ewm(span=3, adjust=False).mean()
        df["macro_tr_sent_ewm3"] = df["macro_tr_sent"].ewm(span=3, adjust=False).mean()
        df["macro_en_sent_ewm3"] = df["macro_en_sent"].ewm(span=3, adjust=False).mean()

        df = df.dropna().reset_index(drop=True)
        frames.append(df)

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["Date", "symbol"]).reset_index(drop=True)

    out_path = "data/processed/panel_dataset.csv"
    panel.to_csv(out_path, index=False)

    news_active_days = (panel["stock_tr_count"] + panel["stock_en_count"] > 0).sum()
    print(f"Panel veri seti hazir: {panel.shape[0]} satir, {panel.shape[1]} sutun -> {out_path}")
    print(f"Tarih araligi: {panel['Date'].min()} -> {panel['Date'].max()}")
    print(f"Hisse bazli aktif haber iceren islem gunu sayisi: {news_active_days}")
    print("Sutunlar:", list(panel.columns))


if __name__ == "__main__":
    build_panel_dataset()
