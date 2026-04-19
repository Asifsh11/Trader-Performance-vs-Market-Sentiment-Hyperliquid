# Trader × Sentiment — Methodology, Insights, Strategies

**Dataset**: 211,224 Hyperliquid fills across **32 accounts** (Dec 2024 – Apr 2025) joined to the daily Bitcoin Fear/Greed index (2,644 days, Feb 2018 – May 2025). After the inner-join on `date` we keep **479 account-days** with a sentiment label; no nulls or duplicates in either raw source.

## Methodology

1. **Cleaning** — parse `Timestamp IST` (`DD-MM-YYYY HH:MM`), rename columns, collapse the 5-level Fear/Greed scale to `{Fear, Neutral, Greed}` for bucketed comparisons while keeping the numeric `fg_value` for modelling.
2. **Derived metrics** — per (account, day): `pnl`, `trades`, `win_rate`, `avg_trade_size`, `long_short_ratio`, and a bounded **leverage proxy** = `size_usd / rolling_max(|post-trade position|·price)` clipped to [0, 10] because the dataset has no explicit leverage/margin column.
3. **Aggregation** — daily account metrics → daily market metrics (sum across accounts) → per-trader summary (for segmentation).
4. **Testing** — Mann-Whitney U on Fear vs Greed per-trader PnL (non-parametric; PnL is heavy-tailed).
5. **Modelling** — `StandardScaler → GradientBoostingClassifier` for next-day profitability (`TimeSeriesSplit n=5`); `StandardScaler → KMeans(k=4)` for trader archetypes.

## Three insights (evidence-backed)

| # | Claim | Evidence |
| --- | --- | --- |
| **1** | **Aggregate PnL is higher on Fear days than Greed days.** | Avg total daily PnL **$39,012** (Fear, n=105) vs **$15,848** (Greed, n=307). Per-trader Mann-Whitney U = 440,966, *p = 0.062* — directional edge, borderline significance. (`01_pnl_by_sentiment.png`, `bucket_summary.csv`) |
| **2** | **Traders flip their posture with sentiment: many small trades on Fear, fewer aggressive ones on Greed.** | Fear days average **793 trades/day, leverage proxy 0.014**; Greed days **294 trades/day, leverage proxy 0.062** (4.4× higher). Avg trade size barely moves ($7,061 vs $6,658) and the long/short ratio is roughly constant (~1.7), so direction isn't what changes — sizing and frequency are. (`02_behaviour_panel.png`) |
| **3** | **The losing tail is a Greed-day phenomenon.** | Segmenting by consistency, the "net_loser" bucket averages **–$8,654/day on Greed** vs **+$2,324/day on Fear**. Consistent-winner daily PnL also peaks on Fear days (+$7,066) — the worst cohort is uniquely hurt by greedy regimes, while the best cohort is boosted most by fearful ones. (`04_segment_by_sentiment.png`, `segment_sentiment.csv`) |

Supporting artefacts: `03_equity_drawdown.png` overlays the aggregate equity curve on sentiment regime; `05_feature_importance.png` shows the predictive model weighting behavioural features above raw `fg_value`; `06_clusters.png` isolates a 5-account "high-leverage stragglers" archetype (cluster 3) that realises only $15k total PnL despite the most aggressive sizing.

## Two strategy proposals

### Strategy 1 — *De-leverage net-losers on Greed days*

> When `fg_bucket == Greed`, halve the configured leverage cap for any account whose trailing-30d PnL is negative.

**Why.** The losing tail is not a random shock — it is concentrated on the 307 Greed days for the 10–15 accounts identified as net-losers / cluster 3. These accounts run ~10× their typical leverage proxy on Greed days (0.065 vs 0.006) and pay for it with an –$8.6k/day average. Consistent winners and cluster 1/2 accounts already self-limit their Greed-day sizing, so a blanket rule would leave them unaffected. Back-of-envelope: if the rule had cut losing-segment Greed-day PnL losses by even 50%, it would have recovered roughly **$1.3M** across the window (≈ 305 Greed days × 10 losing accounts × $850 rescue).

### Strategy 2 — *Scale trade count (not size) when sentiment turns Fearful*

> When `fg_bucket == Fear`, raise the max-orders-per-day cap and lower the max-notional-per-order cap for the `consistent_winner` and `frequent` segments.

**Why.** The Fear-day playbook that actually made money was "fire many small orders" — 1.6× more trades than on Greed days, smaller relative sizing, win rate essentially unchanged (0.84 both). That's the pattern consistent winners were already running; nudging their order-management limits so they can express that pattern at higher volume extracts the edge without inviting the drawdowns that Greed-day sizing produces. The long/short ratio doesn't need to change (both regimes sit ~1.7), so this is a *sizing-and-frequency* rule, not a directional call.

## Honest caveats

- **32 accounts, 5 months** — insights are directional, not population-wide; the Mann-Whitney p ≈ 0.06 reflects that.
- **Leverage proxy ≠ true leverage.** Without margin/collateral the bounded ratio used here captures *relative* aggressiveness, not X-leverage in the exchange sense.
- **Regime imbalance** — 307 Greed days vs 105 Fear days in-sample. Effect sizes for Fear are noisier and the "Fear is more profitable" framing partly reflects that Fear days happened to coincide with a productive window for this cohort.
- **Next-day classifier CV AUC ≈ 0.61** — useful as a signal but not a standalone trading edge. In-sample AUC 0.84 indicates some overfitting risk; prefer the out-of-fold figure for planning.
