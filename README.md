# Trader Performance vs Market Sentiment — Hyperliquid

Primetrade.ai Data Science Intern **Round-0** assignment.

Analyses how Bitcoin Fear/Greed sentiment relates to trader behaviour and
performance on Hyperliquid, using ~211k trader fills (Dec 2024 – Apr 2025)
joined with the daily Fear/Greed index.

## Repo layout

```
Primetree.ai/
├── data/
│   ├── fear_greed_index.csv          # 2,644 daily sentiment rows
│   └── historical_data.csv           # 211,224 trader fills
├── src/
│   ├── data_loader.py                # load + clean + derive leverage_proxy
│   ├── metrics.py                    # daily per-trader / per-market aggregates
│   └── analysis.py                   # end-to-end driver: charts, models, JSON
├── notebook/
│   ├── analysis.ipynb                # narrative notebook (pre-executed)
│   ├── build_notebook.py             # regenerates analysis.ipynb
│   └── outputs/                      # charts + CSV tables
├── model/
│   ├── metrics.json                  # headline numbers quoted in write-up
│   ├── pnl_predictor.joblib          # next-day profitability classifier
│   └── trader_archetypes.joblib      # KMeans clustering pipeline
├── app/streamlit_app.py              # interactive dashboard
├── WRITEUP.md                        # 1-page methodology + insights + strategies
└── README.md
```

## Setup

Tested with the Anaconda Python 3.13 distribution on Windows.

```bash
pip install pandas numpy scikit-learn scipy matplotlib seaborn \
            jupyter nbformat joblib streamlit plotly
```

All other requirements are in `requriments.txt` (the assignment PDF — no
pinned package list was provided).

## How to run

### 1. Regenerate the full analysis (charts, tables, models)

```bash
python -m src.analysis
```

This writes:
- `notebook/outputs/*.png` — six charts referenced in the notebook and write-up
- `notebook/outputs/*.csv` — daily aggregates, segment summaries, cluster profiles
- `model/metrics.json` — every headline number used in the write-up
- `model/pnl_predictor.joblib`, `model/trader_archetypes.joblib` — trained models

### 2. Rebuild / execute the notebook

```bash
python notebook/build_notebook.py
jupyter nbconvert --to notebook --execute notebook/analysis.ipynb --output analysis.ipynb
```

Or just open `notebook/analysis.ipynb` in Jupyter — it's already executed and
embeds all charts.

### 3. Launch the Streamlit dashboard

```bash
streamlit run app/streamlit_app.py
```

Filters by sentiment bucket and date range, renders the same charts as the
notebook, and exposes a "what-if" predictor form backed by the saved model.

## Deliverables (assignment checklist)

| Requirement | Where |
| --- | --- |
| Part A — load, document, align, derive metrics | `src/data_loader.py`, `src/metrics.py`, notebook §Part A |
| Part B — Fear vs Greed performance, behaviour shifts, segments, 3+ insights | notebook §Part B, charts 01–04, `notebook/outputs/bucket_summary.csv` |
| Part C — 2 actionable strategies | `WRITEUP.md`, notebook §Part C |
| Bonus — predictive model | `src/analysis.py::bonus_model`, chart 05 |
| Bonus — clustering | `src/analysis.py::bonus_clustering`, chart 06 |
| Bonus — Streamlit dashboard | `app/streamlit_app.py` |
| Write-up | `WRITEUP.md` (1 page) |

## Key findings (tl;dr)

1. **Fear days are more profitable in aggregate** — avg total daily PnL $39k
   (Fear) vs $16k (Greed) across 105 / 307 days.
2. **Traders are ~2.7× more active on Fear days** but use ~4× lower relative
   position sizing than on Greed days.
3. **Net-losers get wiped out on Greed days** (avg –$8,654/day) while barely
   losing on Fear days (+$2,324/day) — the over-leveraging pattern is
   concentrated in the greedy regime.

See `WRITEUP.md` for the full methodology and strategy proposals.
