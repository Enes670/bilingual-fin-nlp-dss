from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

SYMBOLS = ["BIMAS.IS", "THYAO.IS", "TUPRS.IS", "AKBNK.IS", "ASELS.IS", "KCHOL.IS", "XU100.IS"]
MACRO_SYMBOLS = {
    "USDTRY": "TRY=X",
    "VIX": "^VIX",
    "DXY": "DX-Y.NYB",
    "US10Y": "^TNX"
}

def clean_yf(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df.sort_index()

def download_market_data(start_date="2021-01-01", end_date="2026-12-13"):
    Path("data/raw").mkdir(parents=True, exist_ok=True)

    macro_frames = []
    for name, ticker in MACRO_SYMBOLS.items():
        df_m = clean_yf(yf.download(ticker, start=start_date, end=end_date, auto_adjust=True, progress=False))
        macro_frames.append(df_m["Close"].rename(name))

    macro_df = pd.concat(macro_frames, axis=1).ffill()
    # Veri sizintisini onlemek icin t-1 kapanis degisimlerini t gunune hizala
    macro_shifted = macro_df.pct_change(fill_method=None).shift(1).add_suffix("_ret_lag1")

    for sym in SYMBOLS:
        df = clean_yf(yf.download(sym, start=start_date, end=end_date, auto_adjust=True, progress=False))
        df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
        df["volatility_10d"] = df["log_return"].rolling(10).std()
        df["volume_chg"] = df["Volume"].pct_change(fill_method=None)
        # Tahmin hedefi: t gunu kapanisindan t+1 gunu kapanisina log getiri
        df["target_next_return"] = df["log_return"].shift(-1)

        merged = df.join(macro_shifted, how="left").ffill()
        merged = merged.replace([np.inf, -np.inf], np.nan).dropna()

        clean_name = sym.replace(".IS", "")
        merged.to_csv(f"data/raw/{clean_name}_market.csv")
        print(f"{clean_name}: {len(merged)} islem gunu kaydedildi ({merged.index.min().date()} -> {merged.index.max().date()})")

if __name__ == "__main__":
    download_market_data()
