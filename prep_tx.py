"""Prepare transaction-based datasets (PaySim, AMLworld) into a common format.
Output data/<name>/tx.parquet: r (round), s, d (account idx), lamt (log1p amount, USD for AML), cat (tx category)
       data/<name>/acc.parquet: mule_round (round of first illicit tx RECEIVED; -1 = never)  [ground truth: simulator/eval only]
       data/<name>/meta.json
"""
import sys, json, os, numpy as np, pandas as pd
name, src = sys.argv[1], sys.argv[2]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", name); os.makedirs(out, exist_ok=True)
IS_PS = name.startswith("paysim")
if IS_PS:
    df = pd.read_csv(src, usecols=["step", "type", "amount", "nameOrig", "nameDest", "isFraud"])
    df = df[df.nameDest.str.startswith("C")]
    df["r"] = (df.step - 1) // 24            # 1 round = 1 day; steps 1..743 -> rounds 0..30
    if os.environ.get("TRUNC_ROUND"): df = df[df.r < int(os.environ["TRUNC_ROUND"])]   # leakage audit: raw prefix
    cats = ["CASH_OUT", "TRANSFER", "CASH_IN", "DEBIT", "PAYMENT"]
    df["cat"] = df.type.map({c: i for i, c in enumerate(cats)}).astype(np.int8)
    df["usd"] = df.amount; df["y"] = df.isFraud
    df["src"], df["dst"] = df.nameOrig, df.nameDest
    meta = dict(round_hours=24, dev_rounds=[0, 9], eval_start=10, cats=cats)  # dev = steps 1-240
else:
    df = pd.read_csv(src, dtype=str)
    df.columns = ["ts", "fb", "fa", "tb", "ta", "amt_recv", "cur_recv", "amt_paid", "cur_paid", "fmt", "y"]
    df["ts"] = pd.to_datetime(df.ts, format="%Y/%m/%d %H:%M")
    for c in ["amt_recv", "amt_paid"]: df[c] = df[c].astype(float)
    df["y"] = df.y.astype(int)
    if os.environ.get("TRUNC_ROUND"):   # leakage audit: raw-data prefix (drop every raw row from round TRUNC_ROUND on)
        df = df[df.ts < df.ts.min() + pd.Timedelta(hours=12 * int(os.environ["TRUNC_ROUND"]))]
    # USD rate per currency from cross-currency pairs (median), unlabeled info only
    rates = {"US Dollar": 1.0}
    x = df[(df.cur_paid != df.cur_recv) & (df.amt_paid > 0) & (df.amt_recv > 0)]
    if os.environ.get("FX_PAST"):   # robustness: exchange rates from the development window (days 1-4) only
        x = x[x.ts < x.ts.min() + pd.Timedelta(days=4)]
    for cur in df.cur_paid.unique():
        if cur in rates: continue
        a = x[(x.cur_paid == cur) & (x.cur_recv == "US Dollar")]; b = x[(x.cur_recv == cur) & (x.cur_paid == "US Dollar")]
        rr = np.concatenate([(a.amt_recv / a.amt_paid).values, (b.amt_paid / b.amt_recv).values])
        rates[cur] = float(np.median(rr)) if len(rr) else 1.0
    df["usd"] = df.amt_paid * df.cur_paid.map(rates)
    df["r"] = ((df.ts - df.ts.min()).dt.total_seconds() // (12 * 3600)).astype(int)  # 12h rounds
    if not os.environ.get("FULL_RANGE"): df = df[df.r <= 21]   # days 1-11 (robustness run: FULL_RANGE=1 keeps all days)
    cats = sorted(df.fmt.unique()); df["cat"] = df.fmt.map({c: i for i, c in enumerate(cats)}).astype(np.int8)
    df["src"], df["dst"] = df.fb + "_" + df.fa, df.tb + "_" + df.ta
    df = df[df.src != df.dst]                                 # drop self-transfers (reinvestment)
    meta = dict(round_hours=12, dev_rounds=[0, 7], eval_start=8, cats=cats)  # dev = rounds 0-7 (days 1-4)
if os.environ.get("TIME_INDEX"):   # prefix-stable account index: order of first appearance in time (audit A05)
    df = df.sort_values("ts" if "ts" in df.columns else "step", kind="stable")
    acc = pd.Index(pd.unique(np.column_stack([df.src.values, df.dst.values]).ravel()))
    cats_all = sorted(pd.read_csv(src, usecols=[9], dtype=str).iloc[:, 0].unique()) if not IS_PS else cats
    df["cat"] = df.fmt.map({c: i for i, c in enumerate(cats_all)}).astype(np.int8) if not IS_PS else df.cat
    if not IS_PS: meta["cats"] = cats_all
else:
    acc = pd.Index(pd.unique(np.concatenate([df.src.values, df.dst.values])))
tx = pd.DataFrame({"r": df.r.values.astype(np.int16), "s": acc.get_indexer(df.src).astype(np.int32),
                   "d": acc.get_indexer(df.dst).astype(np.int32), "lamt": np.log1p(df.usd.values).astype(np.float32),
                   "cat": df.cat.values})
yy = df.y.values == 1
first = pd.Series(df.r.values[yy]).groupby(tx.d.values[yy]).min()
mr = np.full(len(acc), -1, np.int16); mr[first.index.values] = first.values
tx.sort_values("r", kind="stable").to_parquet(f"{out}/tx.parquet", index=False)
pd.DataFrame({"mule_round": mr}).to_parquet(f"{out}/acc.parquet", index=False)
if os.environ.get("TIME_INDEX"): pd.DataFrame({"key": acc.values}).to_parquet(f"{out}/acc_keys.parquet", index=False)
meta.update(T=int(tx.r.max()) + 1, n_acc=len(acc), n_tx=len(tx), n_mule=int((mr >= 0).sum()),
            n_recv=int(len(np.unique(tx.d))), mules_per_round=np.bincount(mr[mr >= 0], minlength=int(tx.r.max()) + 1).tolist())
json.dump(meta, open(f"{out}/meta.json", "w"), indent=1); print(name, {k: v for k, v in meta.items() if k != "cats"})
