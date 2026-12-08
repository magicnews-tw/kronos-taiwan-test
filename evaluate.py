"""Score saved Kronos paths against simple baselines.

    python evaluate.py --data data/stocks --index data/index.csv runs/*.pkl

1. Direction : does the average forecast call the index up/down better than "always up"?
2. Ranking   : daily Spearman correlation between forecast and realised stock returns.
3. Volatility: does adding Kronos to a volatility regression lower out-of-sample error?
Test windows can overlap, so every t-statistic uses Newey-West standard errors.
"""
import argparse
import datetime
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

MAX_DAILY_MOVE = 0.115  # Taiwan's daily limit is 10%; anything larger is a data-adjustment artefact


def garman_klass(o, h, l, c, prev_close):
    var = np.log(o / prev_close) ** 2 + .5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    return np.sqrt(np.maximum(var, 1e-7))


def newey_west_t(z, lags=10):
    z = np.asarray(z, float)
    n, c = len(z), z - z.mean()
    s = c @ c / n + 2 * sum((1 - k / (lags + 1)) * (c[k:] @ c[:-k]) / n for k in range(1, lags + 1))
    return z.mean() / np.sqrt(s / n)


def spearman(a, b):
    rank = lambda x: np.argsort(np.argsort(x)).astype(float)
    return np.corrcoef(rank(a), rank(b))[0, 1]


def partial_spearman(a, b, control):
    """Rank correlation of a and b after removing what `control` already explains."""
    ab, ac, bc = spearman(a, b), spearman(a, control), spearman(b, control)
    return (ab - ac * bc) / np.sqrt((1 - ac ** 2) * (1 - bc ** 2))


class Market:
    def __init__(self, folder):
        self.stock, by_day = {}, defaultdict(list)
        for path in sorted(Path(folder).glob("*.csv")):
            df = pd.read_csv(path, dtype={"date": str})
            o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
            vol = garman_klass(o, h, l, c, np.r_[o[0], c[:-1]])
            self.stock[path.stem] = dict(
                pos={d: i for i, d in enumerate(df["date"])}, close=c, vol=vol,
                ret=np.r_[0, np.diff(np.log(c))], logv=np.log(df["volume"].to_numpy(float) + 1))
            for d, v in zip(df["date"], vol):
                by_day[d].append(v)
        self.days = sorted(by_day)
        self.day_pos = {d: i for i, d in enumerate(self.days)}
        self.mvol = np.array([np.mean(by_day[d]) for d in self.days])

    def vol_row(self, ticker, day, H):
        """(HAR features, extra features, target). Everything on the left is known at the close of `day`."""
        s = self.stock[ticker]
        i, j, v, r, q, m = s["pos"][day], self.day_pos[day], s["vol"], s["ret"], s["logv"], self.mvol
        if i < 120 or i + H >= len(v) or j < 22:
            return None
        har = [np.log(v[i]), np.log(v[i-4:i+1].mean()), np.log(v[i-21:i+1].mean())]
        weekday = datetime.date.fromisoformat(day).weekday()
        extra = [np.log(v[i-119:i+1].mean()), r[i], abs(r[i]), min(r[i], 0), r[i-4:i+1].sum(),
                 q[i] - q[i-19:i+1].mean(), q[i-4:i+1].mean() - q[i-19:i+1].mean(),
                 np.log(m[j]), np.log(m[j-4:j+1].mean()), np.log(m[j-21:j+1].mean())]
        extra += [float(weekday == k) for k in range(4)]
        return har, extra, np.log(v[i+1:i+H+1].mean())


def direction_and_ranking(mk, rows, H, index):
    by_day = defaultdict(list)
    for ticker, day, z in rows:
        s = mk.stock[ticker]
        i, c = s["pos"][day], s["close"]
        if i < H or np.abs(c[i+1:i+H+1] / c[i:i+H] - 1).max() > MAX_DAILY_MOVE:
            continue
        own = float(np.mean(z[:, -1, 3] / z[:, 0, 3] - 1))   # vs the model's own reconstruction of today
        real = float(np.mean(z[:, -1, 3]) / c[i] - 1)        # vs today's actual close
        by_day[day].append((own, real, c[i+H] / c[i] - 1, -(c[i] / c[i-H] - 1)))
    days = [d for d in sorted(by_day) if len(by_day[d]) > 30]
    day = {d: np.array(by_day[d]) for d in days}
    print(f"  ranking    ({len(days)} days)")
    for name, col in (("Kronos", 0), ("Kronos, vs actual close", 1), ("baseline: short-term reversal", 3)):
        ic = np.array([spearman(day[d][:, col], day[d][:, 2]) for d in days])
        print(f"    {name:<41} IC {ic.mean():+.4f}  t={newey_west_t(ic):+.1f}")
    for name, col in (("Kronos", 0), ("Kronos, vs actual close", 1)):
        ic = np.array([partial_spearman(day[d][:, col], day[d][:, 2], day[d][:, 3]) for d in days])
        half = len(ic) // 2
        print(f"    {name + ', net of reversal':<41} IC {ic.mean():+.4f}  t={newey_west_t(ic):+.1f}   "
              f"1st half {ic[:half].mean():+.4f}  2nd half {ic[half:].mean():+.4f}")
    pos = {d: i for i, d in enumerate(index["date"])}
    level = index["close"].to_numpy(float)
    days = [d for d in days if d in pos and pos[d] + H < len(level)]
    up = np.array([level[pos[d] + H] > level[pos[d]] for d in days])
    hit = np.array([day[d][:, 0].mean() > 0 for d in days]) == up
    print(f"  direction  ({len(days)} days)\n    Kronos {hit.mean():.1%}   always up {up.mean():.1%}   "
          f"difference {hit.mean() - up.mean():+.1%}  t={newey_west_t(hit * 1. - up):+.1f}")


def volatility(mk, rows, H, every):
    data = []
    for ticker, day, z in rows:
        f = mk.vol_row(ticker, day, H)
        if f is None:
            continue
        z = np.maximum(z, 1e-3)
        o, h, l, c = (z[:, 1:, k] for k in range(4))
        h, l = np.maximum(np.maximum(h, o), c), np.minimum(np.minimum(l, o), c)
        kronos = float(garman_klass(o, h, l, c, z[:, :-1, 3]).mean())
        data.append((day, ticker, f[0] + f[1] + [np.log(kronos)], f[2]))
    data.sort(key=lambda r: r[:2])
    d, X, y = np.array([r[0] for r in data]), np.array([r[2] for r in data]), np.array([r[3] for r in data])
    days, n = sorted(set(d)), X.shape[1]
    first, step = len(days) // 3, max(1, 30 // every)
    sets = {"HAR": [0, 1, 2], "HAR+K": [0, 1, 2, n-1], "strong": list(range(n-1)), "strong+K": list(range(n))}
    pred = {k: np.full(len(y), np.nan) for k in sets}
    for s in range(first, len(days), step):
        train = d <= mk.days[mk.day_pos[days[s]] - H]        # only days whose outcome is already known
        test = (d >= days[s]) & (d <= days[min(s + step - 1, len(days) - 1)])
        mu, sd = X[train].mean(0), X[train].std(0) + 1e-9
        Z = (X - mu) / sd
        for k, cols in sets.items():
            A = np.c_[np.ones(train.sum()), Z[train][:, cols]]
            w = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ y[train])
            pred[k][test] = np.c_[np.ones(test.sum()), Z[test][:, cols]] @ w
    ok = ~np.isnan(pred["HAR"])
    err = {k: (p - y) ** 2 for k, p in pred.items()}
    var = ((y - y[ok].mean()) ** 2)[ok].mean()
    print(f"  volatility ({len(days) - first} out-of-sample days, {ok.sum()} forecasts)")
    for base, plus in (("HAR", "HAR+K"), ("strong", "strong+K")):
        gain = np.array([(err[base] - err[plus])[ok & (d == u)].mean() for u in days[first:]])
        e, half = err[base][ok].mean(), len(gain) // 2
        print(f"    {base:<6} R2 {1 - e/var:.4f} -> {1 - err[plus][ok].mean()/var:.4f}   "
              f"MSE {-gain.mean()/e:+.2%}  t={newey_west_t(gain):+.1f}   "
              f"1st half {-gain[:half].mean()/e:+.2%}  2nd half {-gain[half:].mean()/e:+.2%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--index", required=True, help="CSV with date,close")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    mk, index = Market(a.data), pd.read_csv(a.index, dtype={"date": str})
    for path in a.runs:
        with open(path, "rb") as f:
            run = pickle.load(f)
        p = run["args"]
        print(f"\n{p['model']}  lookback={p['lookback']}  horizon={p['horizon']}  T={p['temperature']}")
        direction_and_ranking(mk, run["rows"], p["horizon"], index)
        volatility(mk, run["rows"], p["horizon"], p["every"])


if __name__ == "__main__":
    main()
