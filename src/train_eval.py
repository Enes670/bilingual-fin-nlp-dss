import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
SEQ_LEN = 10
BATCH_SIZE = 64
EPOCHS = 25
LR = 1e-3

STOCKS = ["BIMAS", "THYAO", "TUPRS", "AKBNK", "ASELS", "KCHOL"]
STOCK2ID = {s: i for i, s in enumerate(STOCKS)}

PRICE_FEATURES = [
    "log_return", "volatility_10d", "volume_chg",
    "ret_lag1", "ret_lag2", "ret_lag5",
    "ma5_ratio", "ma20_ratio"
]

MULTIMODAL_FEATURES = PRICE_FEATURES + [
    "USDTRY_ret_lag1", "VIX_ret_lag1", "DXY_ret_lag1", "US10Y_ret_lag1", "xu100_ret_lag1",
    "stock_tr_sent", "stock_en_sent", "stock_tr_count", "stock_en_count",
    "macro_tr_sent", "macro_en_sent", "macro_tr_count", "macro_en_count",
    "stock_tr_sent_ewm3", "stock_en_sent_ewm3", "macro_tr_sent_ewm3", "macro_en_sent_ewm3"
]

FOLDS = [
    {"name": "Fold_2024", "train_end": "2024-01-01", "test_end": "2025-01-01"},
    {"name": "Fold_2025", "train_end": "2025-01-01", "test_end": "2026-01-01"},
    {"name": "Fold_2026", "train_end": "2026-01-01", "test_end": "2027-01-01"},
]


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TemporalAttentionGRU(nn.Module):
    def __init__(self, num_features: int, num_stocks: int = 6, hidden_dim: int = 32):
        super().__init__()
        self.stock_emb = nn.Embedding(num_stocks, 4)
        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )
        self.attn = nn.Linear(hidden_dim, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + 4, 24),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(24, 1)
        )

    def forward(self, x_seq: torch.Tensor, stock_id: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x_seq)
        weights = torch.softmax(self.attn(out), dim=1)
        context = torch.sum(out * weights, dim=1)
        emb = self.stock_emb(stock_id)
        combined = torch.cat([context, emb], dim=-1)
        return self.head(combined).squeeze(-1)


def build_sequences(df: pd.DataFrame, feature_cols: list[str], seq_len: int = SEQ_LEN):
    X_list, s_list, y_list, meta_rows = [], [], [], []

    for sym, grp in df.groupby("symbol", sort=False):
        grp = grp.sort_values("Date").reset_index(drop=True)
        feats = grp[feature_cols].values.astype(np.float32)
        targets = grp["target_next_return"].values.astype(np.float32)
        dates = grp["Date"].values
        closes = grp["Close"].values
        sid = STOCK2ID[sym]

        for idx in range(seq_len - 1, len(grp)):
            X_list.append(feats[idx - seq_len + 1 : idx + 1])
            s_list.append(sid)
            y_list.append(targets[idx])
            meta_rows.append({
                "Date": dates[idx],
                "symbol": sym,
                "Close": float(closes[idx]),
                "actual_next_return": float(targets[idx])
            })

    return (
        np.array(X_list, dtype=np.float32),
        np.array(s_list, dtype=np.int64),
        np.array(y_list, dtype=np.float32),
        pd.DataFrame(meta_rows)
    )


def evaluate_predictions(df_pred: pd.DataFrame, pred_col: str) -> dict:
    y_true = df_pred["actual_next_return"].values
    y_hat = df_pred[pred_col].values

    rmse = float(np.sqrt(np.mean((y_true - y_hat) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_hat)))
    dir_acc = float(np.mean(np.sign(y_true) == np.sign(y_hat)) * 100.0)
    ic = float(pd.Series(y_hat).corr(pd.Series(y_true), method="spearman"))

    # Basit long/flat strateji on izlemesi (10 bps islem maliyeti dahil)
    df_tmp = df_pred.copy()
    df_tmp["signal"] = (df_tmp[pred_col] > 0.0).astype(float)
    df_tmp = df_tmp.sort_values(["symbol", "Date"])
    df_tmp["turnover"] = df_tmp.groupby("symbol")["signal"].diff().abs().fillna(df_tmp["signal"])
    df_tmp["net_ret"] = df_tmp["signal"] * df_tmp["actual_next_return"] - 0.001 * df_tmp["turnover"]

    daily_port = df_tmp.groupby("Date")["net_ret"].mean()
    sharpe = float((daily_port.mean() / (daily_port.std() + 1e-8)) * np.sqrt(252))
    cum_ret = float((np.exp(daily_port.sum()) - 1.0) * 100.0)

    return {
        "RMSE": round(rmse, 5),
        "MAE": round(mae, 5),
        "Directional_Acc_%": round(dir_acc, 2),
        "Spearman_IC": round(ic, 4),
        "Preview_Sharpe": round(sharpe, 2),
        "Preview_CumRet_%": round(cum_ret, 2)
    }


def run_walk_forward_experiment(panel: pd.DataFrame, feature_cols: list[str], model_label: str) -> pd.DataFrame:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_test_preds = []

    for fold in FOLDS:
        train_end = fold["train_end"]
        test_end = fold["test_end"]

        train_df = panel[panel["Date"] < train_end].copy()
        scaler = StandardScaler()
        scaler.fit(train_df[feature_cols])

        scaled_panel = panel.copy()
        scaled_panel[feature_cols] = scaler.transform(panel[feature_cols])

        X_all, s_all, y_all, meta_all = build_sequences(scaled_panel, feature_cols, SEQ_LEN)

        train_mask = (meta_all["Date"] < train_end).values
        test_mask = ((meta_all["Date"] >= train_end) & (meta_all["Date"] < test_end)).values

        X_train, s_train, y_train = X_all[train_mask], s_all[train_mask], y_all[train_mask]
        X_test, s_test = X_all[test_mask], s_all[test_mask]
        meta_test = meta_all[test_mask].copy().reset_index(drop=True)
        meta_test["fold"] = fold["name"]

        train_ds = TensorDataset(
            torch.tensor(X_train),
            torch.tensor(s_train),
            torch.tensor(y_train)
        )
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

        model = TemporalAttentionGRU(num_features=len(feature_cols)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        criterion = nn.HuberLoss(delta=0.02)

        model.train()
        for _ in range(EPOCHS):
            for bx, bs, by in train_loader:
                bx, bs, by = bx.to(device), bs.to(device), by.to(device)
                optimizer.zero_grad()
                preds = model(bx, bs)
                loss = criterion(preds, by)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            test_preds = model(
                torch.tensor(X_test).to(device),
                torch.tensor(s_test).to(device)
            ).cpu().numpy()

        meta_test[model_label] = test_preds
        all_test_preds.append(meta_test)

    return pd.concat(all_test_preds, ignore_index=True)


def main():
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv("data/processed/panel_dataset.csv")

    print("Model A (Baseline: Sadece Fiyat/Teknik) Walk-Forward egitiliyor...")
    df_base = run_walk_forward_experiment(panel, PRICE_FEATURES, "pred_baseline")

    print("Model B (Hibrit: Fiyat + Makro + TR/EN FinBERT) Walk-Forward egitiliyor...")
    df_multi = run_walk_forward_experiment(panel, MULTIMODAL_FEATURES, "pred_multimodal")

    merged_preds = df_base.merge(
        df_multi[["Date", "symbol", "pred_multimodal"]],
        on=["Date", "symbol"],
        how="inner"
    )
    merged_preds.to_csv("data/processed/walk_forward_predictions.csv", index=False)

    results = {
        "Overall_2024_2026": {
            "Baseline_Price_Only": evaluate_predictions(merged_preds, "pred_baseline"),
            "Hybrid_Price_Macro_BilingualNLP": evaluate_predictions(merged_preds, "pred_multimodal")
        },
        "News_Dense_Regime_2026": {
            "Baseline_Price_Only": evaluate_predictions(
                merged_preds[merged_preds["Date"] >= "2026-01-01"], "pred_baseline"
            ),
            "Hybrid_Price_Macro_BilingualNLP": evaluate_predictions(
                merged_preds[merged_preds["Date"] >= "2026-01-01"], "pred_multimodal"
            )
        }
    }

    with open("data/processed/experiment_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n=== GENEL WALK-FORWARD SONUCLARI (2024 - 2026) ===")
    print(pd.DataFrame(results["Overall_2024_2026"]).T.to_string())

    print("\n=== HABER YOGUN DONEM SONUCLARI (2026) ===")
    print(pd.DataFrame(results["News_Dense_Regime_2026"]).T.to_string())
    print("\nDetayli tahminler kaydedildi -> data/processed/walk_forward_predictions.csv")


if __name__ == "__main__":
    main()
