"""Run Kronos over a folder of daily OHLCV files and save every sampled path.

Each CSV is one stock: date,open,high,low,close,volume (split/dividend adjusted, oldest first).
At test day t the model sees the last `lookback` bars up to and including t, plus the
calendar dates of the next `horizon` trading days. It never sees a future price.

    git clone https://github.com/shiyu-coder/Kronos
    python predict.py --data data/stocks --kronos Kronos --model Kronos-small --lookback 120
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load_jobs(folder, lookback, horizon, start, every):
    stocks = {}
    for path in sorted(Path(folder).glob("*.csv")):
        df = pd.read_csv(path, dtype={"date": str})
        price = df[["open", "high", "low", "close"]].to_numpy(float)
        volume = df["volume"].to_numpy(float)
        bars = np.c_[price, volume, volume * price.mean(1)]
        day = pd.to_datetime(df["date"])
        zero = np.zeros(len(df))
        stamps = np.c_[zero, zero, day.dt.weekday, day.dt.day, day.dt.month].astype("float32")
        stocks[path.stem] = (df["date"].tolist(), bars, stamps)
    calendar = sorted({d for dates, _, _ in stocks.values() for d in dates if d >= start})
    test_days = set(calendar[::every])
    return [
        (ticker, dates[i], bars, stamps, i)
        for ticker, (dates, bars, stamps) in stocks.items()
        for i in range(lookback - 1, len(dates) - horizon)
        if dates[i] in test_days
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--kronos", default="Kronos", help="path to the cloned Kronos repo")
    ap.add_argument("--model", default="Kronos-small")
    ap.add_argument("--lookback", type=int, default=120)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--every", type=int, default=3, help="test every N trading days")
    ap.add_argument("--start", default="2024-07-01", help="Kronos pre-training data ends June 2024")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sys.path.insert(0, a.kronos)
    from model import Kronos, KronosTokenizer
    from model.kronos import sample_from_logits

    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base").cuda().eval()
    model = Kronos.from_pretrained("NeoQuasar/" + a.model).cuda().eval()
    jobs = load_jobs(a.data, a.lookback, a.horizon, a.start, a.every)
    print(f"{len(jobs)} forecasts", flush=True)

    def sample(logits):
        return sample_from_logits(logits.float(), temperature=a.temperature, top_k=0,
                                  top_p=a.top_p, sample_logits=True)

    torch.manual_seed(0)
    L, H, N = a.lookback, a.horizon, a.samples
    rows, t0 = [], time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(0, len(jobs), a.batch):
            batch = jobs[k:k + a.batch]
            x = np.stack([bars[i - L + 1:i + 1] for _, _, bars, _, i in batch])
            mean, std = x.mean(1, keepdims=True), x.std(1, keepdims=True) + 1e-5
            x = torch.tensor(np.clip((x - mean) / std, -5, 5), dtype=torch.float32).cuda()
            stamp = torch.tensor(np.stack([s[i - L + 1:i + 1 + H] for _, _, _, s, i in batch])).cuda()
            s1, s2 = tokenizer.encode(x, half=True)
            for h in range(H):
                logits, context = model.decode_s1(s1, s2, stamp[:, :L + h])
                logits = logits[:, -1]
                if h == 0:  # the history is shared, so fan out into N paths only after the first pass
                    logits, context, s1, s2, stamp = (
                        v.repeat_interleave(N, 0) for v in (logits, context, s1, s2, stamp))
                new1 = sample(logits)
                new2 = sample(model.decode_s2(context, new1)[:, -1])
                s1, s2 = torch.cat([s1, new1], 1), torch.cat([s2, new2], 1)
            # Keep H+1 bars: the first one is the model's own reconstruction of day t.
            paths = tokenizer.decode([s1, s2], half=True)[:, -H - 1:, :4].float().cpu().numpy()
            paths = paths.reshape(len(batch), N, H + 1, 4) * std[:, None, :, :4] + mean[:, None, :, :4]
            rows += [(b[0], b[1], p.astype("float32")) for b, p in zip(batch, paths)]
            if (k // a.batch) % 100 == 0:
                print(f"{k}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    with open(a.out, "wb") as f:
        pickle.dump({"args": vars(a), "rows": rows}, f)
    print(f"saved {a.out}  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
