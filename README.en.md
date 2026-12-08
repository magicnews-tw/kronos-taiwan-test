# Kronos on Taiwan stocks: loses to "always up" on direction, but genuinely helps with volatility

[繁體中文](README.md)

[Kronos](https://github.com/shiyu-coder/Kronos) is an open-source foundation model for candlestick data (AAAI 2026). We tested it zero-shot on 61 Taiwan-listed securities from July 2024 to December 2026.

- **Index direction: not usable.** All ten configurations lost to always guessing "up".
- **Stock volatility: useful.** Added to an already decent model, it cut 5-day forecast error by a further 2.5% to 5.8%.
- **Next-day stock ranking: a weak signal that depends on the settings.** It shows up with a 120-day lookback and disappears or reverses at 400 days.

![How much Kronos cuts volatility forecast error](volatility.en.svg)

## Results

### Index direction

The average forecast across the 61 securities is used to call the TAIEX up or down.

| Horizon | Kronos hit rate (range across configs) | Always up | Test days |
|---|---|---|---|
| Next day | 46.6% to 52.4% | 55.3% | 590 |
| Next 5 days | 47.4% to 52.6% | 59.2% | 196 |

### Stock volatility

There are two baselines: standard HAR, and a stronger one that adds volume, market volatility, returns and weekday (17 variables). The table shows the stronger baseline before and after adding Kronos, with a 120-day lookback.

| Horizon | Model | T | Out-of-sample R² | MSE | t-stat |
|---|---|---|---|---|---|
| 5 days | base | 0.6 | 0.612 → 0.635 | −5.83% | 3.0 |
| 5 days | small | 0.6 | 0.612 → 0.628 | −4.17% | 2.6 |
| 5 days | base | 1.0 | 0.612 → 0.625 | −3.37% | 3.3 |
| 5 days | small | 1.0 | 0.612 → 0.622 | −2.49% | 2.7 |
| Next day | base | 0.6 | 0.507 → 0.516 | −1.65% | 4.8 |
| Next day | small | 0.6 | 0.507 → 0.516 | −1.65% | 4.5 |

Every row improves in both the first and the second half of the test period.

### Stock ranking

Daily Spearman correlation between forecast and realised returns (Rank IC). "Net of reversal" removes the well-known tendency of yesterday's losers to bounce.

| Next day | T | Rank IC | Net of reversal | t-stat (net) |
|---|---|---|---|---|
| base, 120-day lookback | 0.6 | +0.024 | +0.022 | 3.4 |
| small, 120-day lookback | 0.6 | +0.014 | +0.012 | 1.7 |
| base, 120-day lookback | 1.0 | +0.012 | +0.010 | 1.7 |
| small, 120-day lookback | 1.0 | +0.003 | +0.002 | 0.4 |
| base, 400-day lookback | 1.0 | −0.022 | −0.020 | −2.4 |
| small, 400-day lookback | 1.0 | −0.016 | −0.016 | −2.1 |
| Reversal rule alone | | +0.031 | | |

The table measures forecast returns from the model's own reconstruction of today's close. Measured from the actual close, the best configuration (base, 120 days, T=0.6) reaches +0.036, slightly above the reversal rule's +0.031. Both versions are in results.txt. Trading costs and execution are not modelled.

Full output for all ten configurations is in [results.txt](results.txt).

## If you plan to use Kronos

1. **Use it for risk, not direction.** Position sizing, stop distances and options all need a volatility estimate.
2. **Tune the temperature first.** At a 120-day lookback, T=0.6 beat T=1.0 on both volatility and ranking.
3. **Longer lookback is not better.** In the next-day test at T=1.0, 120 days beat 400.
4. **Start with small.** About 12,000 five-day forecasts take 3 minutes on an RTX 5090 laptop GPU. Base takes 14 minutes or more.

## Method

- **No look-ahead.** The paper says pre-training data ends in June 2024, so testing starts in July 2024. The model sees bars up to that day's close, plus the dates of upcoming trading days.
- **Universe fixed before the test.** The 60 stocks with the highest turnover in the first half of 2024, plus the 0050 ETF. The list was set before the test period and nothing was dropped along the way. See [stocks_list.txt](stocks_list.txt).
- **16 sampled paths per forecast**, top-p 0.9. Next-day tests run every day; 5-day tests run every third trading day.
- **Volatility is Garman-Klass**, using open, high, low and close. Regressions are refitted walk-forward, using only days whose outcome was already known.
- **t-stats use Newey-West errors**, because 5-day windows overlap.

## Scope

- Daily bars of large Taiwan stocks only. No fine-tuning, no Kronos-mini, no other markets.
- We ran T=1.0 first and added T=0.6 after seeing those results, so this was not pre-registered. The paper uses 0.6 for price forecasting. For volatility it uses T=0.9 with one path, which we did not reproduce.
- The paper lists Taiwan as an out-of-distribution market, yet its dataset table (Table 13) also includes the Taiwan Stock Exchange. We cannot tell which is right.
- With ten configurations and three questions, a single t-stat near 2 means little. Consistency across rows is the better guide.

## Run it yourself

- [`predict.py`](predict.py) runs Kronos day by day and saves every sampled path.
- [`evaluate.py`](evaluate.py) scores those paths against the baselines.
- [`results.txt`](results.txt) is our full output.

Prepare one CSV per stock (`date,open,high,low,close,volume`, adjusted, oldest first) and one index file (`date,close`). Raw price data is not included.

```bash
git clone https://github.com/shiyu-coder/Kronos
git -C Kronos checkout 67b630e
pip install -r requirements.txt
mkdir runs

# next 5 days, tested every 3 trading days
python predict.py --data data/stocks --model Kronos-small --temperature 0.6 --out runs/small_h5.pkl

# next day, tested daily
python predict.py --data data/stocks --model Kronos-base --temperature 0.6 --horizon 1 --every 1 --out runs/base_h1.pkl

python evaluate.py --data data/stocks --index data/index.csv runs/small_h5.pkl runs/base_h1.pkl
```

An NVIDIA GPU is required. For other markets, change `MAX_DAILY_MOVE` in `evaluate.py`, which is set for Taiwan's daily price limit.

If you test another market, open an issue and tell us what you found.

## About us

[MagicNews](https://magicnews.tw/) is a daily news briefing from Taiwan, written in Traditional Chinese, covering what actually changed in AI, world affairs and markets. This test came out of evaluating new tools for our [Taiwan market model](https://magicnews.tw/tw-stock/).

---

Data: [Taiwan Stock Exchange](https://www.twse.com.tw/) and [Taipei Exchange](https://www.tpex.org.tw/). Figures are our own calculations and do not represent either institution. Code and text were written with help from AI (Claude). This is a research note, not investment advice. We are not affiliated with the Kronos team. Code is MIT licensed.
