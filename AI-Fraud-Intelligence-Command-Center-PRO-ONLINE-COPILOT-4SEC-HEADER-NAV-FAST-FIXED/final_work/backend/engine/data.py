from __future__ import annotations

import numpy as np
import pandas as pd


MERCHANTS = [
    "Amazon", "Walmart", "Flipkart", "Paytm", "Uber", "Swiggy",
    "Zomato", "Myntra", "Apple Store", "Google", "Netflix", "Steam"
]
LOCATIONS = [
    "Hyderabad", "Bengaluru", "Chennai", "Mumbai", "Delhi",
    "Pune", "Kolkata", "Vijayawada", "Visakhapatnam", "Tirupati"
]
DEVICES = ["Android", "iPhone", "Windows", "Mac", "Tablet"]
PAYMENT_METHODS = ["UPI", "Card", "NetBanking", "Wallet"]


def generate_transactions(n: int = 600, seed: int | None = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = max(1, int(n))

    customer_num = rng.integers(1001, 1121, n)
    customer_id = np.array([f"C{x}" for x in customer_num])
    merchant = rng.choice(MERCHANTS, n)
    location = rng.choice(LOCATIONS, n)
    device = rng.choice(DEVICES, n)
    payment = rng.choice(PAYMENT_METHODS, n)

    amount = np.clip(rng.lognormal(mean=7.2, sigma=1.0, size=n), 50, 150000)
    hours = rng.integers(0, 24, n)
    minutes = rng.integers(0, 60, n)
    seconds = rng.integers(0, 60, n)

    start = pd.Timestamp("2026-01-01")
    day_offsets = rng.integers(0, 90, n)
    timestamp = (
        start
        + pd.to_timedelta(day_offsets, unit="D")
        + pd.to_timedelta(hours, unit="h")
        + pd.to_timedelta(minutes, unit="m")
        + pd.to_timedelta(seconds, unit="s")
    )

    # Deterministic synthetic fraud signal with several realistic patterns.
    unusual_hour = ((hours <= 4) | (hours >= 23))
    high_amount = amount > np.quantile(amount, 0.90)
    risky_payment = np.isin(payment, ["Wallet", "Card"])
    risky_location = np.isin(location, ["Delhi", "Mumbai"])
    fraud_probability = (
        0.015
        + 0.16 * unusual_hour
        + 0.18 * high_amount
        + 0.07 * risky_payment
        + 0.06 * risky_location
        + rng.normal(0, 0.035, n)
    )
    fraud_probability = np.clip(fraud_probability, 0.005, 0.92)
    is_fraud = rng.random(n) < fraud_probability

    df = pd.DataFrame({
        "id": [f"TX{100000 + i}" for i in range(n)],
        "customer_id": customer_id,
        "timestamp": timestamp,
        "amount": amount.round(2),
        "merchant": merchant,
        "location": location,
        "device": device,
        "payment_method": payment,
        "is_fraud": is_fraud.astype(int),
    })
    return compute_features(df)


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out["hour"] = out["timestamp"].dt.hour.fillna(12).astype(int)
    out["amount"] = pd.to_numeric(out["amount"], errors="coerce").fillna(0.0)
    out["is_fraud"] = pd.to_numeric(out["is_fraud"], errors="coerce").fillna(0).astype(int)

    # Useful behavioral features expected by the local fraud engine.
    customer_mean = out.groupby("customer_id")["amount"].transform("mean").replace(0, np.nan)
    out["amount_vs_customer_avg"] = (out["amount"] / customer_mean).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    out["night_activity"] = ((out["hour"] < 6) | (out["hour"] >= 23)).astype(int)
    out["high_amount"] = (out["amount"] >= out["amount"].quantile(0.90)).astype(int)
    out["velocity_proxy"] = out.groupby("customer_id")["id"].transform("count")
    return out
