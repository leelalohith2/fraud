from __future__ import annotations
import numpy as np
import pandas as pd


def kpis(df):
    total = len(df)
    fraud = int(df["is_fraud"].sum())
    protected = float(df.loc[df["risk_level"].isin(["High", "Fraud"]), "amount"].sum())
    prevention = round((fraud / total) * 100, 1) if total else 0
    avg_risk = round(float(df["hybrid_score"].mean()), 1) if total else 0
    return {
        "total": total,
        "fraud": fraud,
        "protected": protected,
        "fraud_rate": prevention,
        "avg_risk": avg_risk,
    }


def risk_distribution(df):
    order = ["Safe", "Low", "Medium", "High", "Fraud"]
    counts = df["risk_level"].value_counts().reindex(order, fill_value=0)
    return [{"level": k, "count": int(v)} for k, v in counts.items()]


def hourly_fraud(df):
    g = df.groupby("hour").agg(total=("id", "count"), fraud=("is_fraud", "sum")).reindex(range(24), fill_value=0)
    return [{"hour": int(i), "total": int(r["total"]), "fraud": int(r["fraud"])} for i, r in g.iterrows()]


def customer_profiles(df):
    g = df.groupby("customer_id").agg(
        total_transactions=("id", "count"),
        total_fraud=("is_fraud", "sum"),
        total_amount=("amount", "sum"),
        risk_score=("hybrid_score", "mean"),
    ).reset_index()
    g["fraud_rate"] = np.round(g["total_fraud"] / g["total_transactions"] * 100, 2)
    g["risk_score"] = np.round(g["risk_score"], 2)
    return g.sort_values(["risk_score", "total_fraud"], ascending=False)


def merchant_stats(df):
    g = df.groupby("merchant").agg(
        total_transactions=("id", "count"),
        fraud=("is_fraud", "sum"),
        total_amount=("amount", "sum"),
        avg_risk=("hybrid_score", "mean"),
    ).reset_index()
    g["fraud_rate"] = np.round(g["fraud"] / g["total_transactions"] * 100, 2)
    g["avg_risk"] = np.round(g["avg_risk"], 2)
    return g.sort_values("fraud_rate", ascending=False)


def location_stats(df):
    g = df.groupby("location").agg(
        total=("id", "count"), fraud=("is_fraud", "sum"), avg_risk=("hybrid_score", "mean")
    ).reset_index()
    g["fraud_rate"] = np.round(g["fraud"] / g["total"] * 100, 2)
    g["avg_risk"] = np.round(g["avg_risk"], 2)
    return g


def forecast(df, periods, freq):
    """Generate a lightweight, data-grounded fraud-event forecast.

    The baseline is the observed fraud count per requested time bucket, with
    a small trend adjustment learned only from the historical series. No
    future/historical observations are fabricated.
    """
    if periods <= 0 or df is None or df.empty:
        return []

    work = df[["timestamp", "is_fraud"]].copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work["is_fraud"] = pd.to_numeric(work["is_fraud"], errors="coerce")
    work = work.dropna(subset=["timestamp", "is_fraud"])
    if work.empty:
        return []

    freq_map = {"hour": "h", "day": "D", "week": "W"}
    offset_map = {"hour": pd.Timedelta(hours=1), "day": pd.Timedelta(days=1), "week": pd.Timedelta(weeks=1)}
    rule = freq_map.get(freq, "D")
    offset = offset_map.get(freq, pd.Timedelta(days=1))

    series = work.set_index("timestamp")["is_fraud"].resample(rule).sum().astype(float)
    if series.empty:
        return []

    # Fill missing historical buckets with zero so the baseline reflects the
    # actual observation window rather than only buckets containing events.
    series = series.asfreq(rule, fill_value=0.0)
    recent = series.tail(min(14, len(series)))
    baseline = float(recent.mean()) if len(recent) else float(series.mean())

    # Estimate a conservative trend from the recent history. Clamp it to avoid
    # unstable extrapolation on a small synthetic/demo dataset.
    if len(recent) >= 4:
        x = np.arange(len(recent), dtype=float)
        slope = float(np.polyfit(x, recent.to_numpy(dtype=float), 1)[0])
        trend_per_step = float(np.clip(slope, -0.25 * max(baseline, 1.0), 0.25 * max(baseline, 1.0)))
    else:
        trend_per_step = 0.0

    last = series.index.max()
    start = pd.Timestamp(last) + offset
    out = []
    for i in range(1, int(periods) + 1):
        predicted = max(0.0, baseline + trend_per_step * i)
        uncertainty = max(1.0, 0.35 * np.sqrt(max(predicted, 1.0)) + 0.15 * max(baseline, 1.0))
        out.append({
            "label": str(start + (i - 1) * offset),
            "predicted": round(predicted, 2),
            "lower": round(max(0.0, predicted - uncertainty), 2),
            "upper": round(predicted + uncertainty, 2),
        })
    return out
