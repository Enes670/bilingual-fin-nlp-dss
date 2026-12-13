# Bilingual Financial NLP & Leakage-Free Time-Series DSS

Two-phase Undergraduate Final Thesis combining Turkish & English Financial Sentiment Analysis (FinBERT), Macroeconomic Indicators, and Temporal Attention GRU models under strict Walk-Forward validation.

## Phase 1 Results (2024 - 2026 Walk-Forward, 10 bps Tx Cost)
- **Equal-Weight Buy & Hold:** Return `+137.42%` | Sharpe `1.16` | MaxDD `-19.59%`
- **Baseline (Price Only):** Return `+30.93%` | Sharpe `0.58` | MaxDD `-13.80%`
- **Hybrid (Price + Macro + TR/EN FinBERT):** Return `+32.48%` | Sharpe `1.08` | MaxDD `-8.39%`

## Run Pipeline
```bash
source venv/Scripts/activate
python src/fetch_market.py
python src/fetch_news.py
python src/nlp_scorer.py
python src/build_dataset.py
python src/train_eval.py
python src/portfolio_backtest.py
```
