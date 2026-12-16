"""
measure_benchmarks.py — Vespera IDS
Reproducible latency and accuracy benchmarking on REAL held-out datasets:
  1. CIRA-CIC-DoHBrw-2020 (dhoogla/cicdohbrw2020): 128,000 held-out DoH flows
     from L2-BenignDoH-MaliciousDoH.parquet (zero overlap with 140,661 train).
  2. Plaintext DNS Tunneling Dataset (saurabhshahane/dns-tunneling-queries-classification):
     5,000 disjoint held-out FQDN queries from validating.csv / golden_validation.parquet.

No synthetic accuracy datasets are used.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from cira_pipeline import (
    CiraTier1Classifier,
    CiraTier2Classifier,
    DEFAULT_CIRA_T1_MODEL,
    DEFAULT_CIRA_T2_MODEL,
    evaluate_cira_models,
    load_cira_splits,
)
from config import get_config
from prepare_and_train import (
    _load_query_csv,
    download_plaintext_dataset,
    extract_plaintext_features,
)
from tier1_triage import (
    FEATURE_NAMES as T1_FEATURES,
    Tier1Classifier,
    extract_stateless_features,
)
from tier2_analysis import (
    FEATURE_NAMES as T2_FEATURES,
    Tier2Classifier,
)


def _calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / max(1, fp + tn)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def benchmark_plaintext_dns(n_latency_samples: int = 10_000) -> Dict[str, Any]:
    """
    Benchmark Tier-1 and Tier-2 on the held-out plaintext DNS validating.csv
    (N=5,000 real unseen FQDN queries).
    """
    cfg = get_config()
    _, val_csv = download_plaintext_dataset(Path("data/raw"))
    val_domains, y_val = _load_query_csv(val_csv)

    golden_path = Path(cfg.promotion.golden_dataset_path)
    if golden_path.exists():
        gdf = pd.read_parquet(golden_path)
        if len(gdf) == len(y_val) and set(T2_FEATURES).issubset(gdf.columns):
            X1_val = gdf[T1_FEATURES].values.astype(np.float32)
            X2_val = gdf[T2_FEATURES].values.astype(np.float32)
            y_val = pd.to_numeric(gdf["label"]).astype(int).values
            val_domains = gdf["query_name"].astype(str).to_numpy()
        else:
            X1_val, X2_val = extract_plaintext_features(val_domains, use_state_cache=True)
    else:
        X1_val, X2_val = extract_plaintext_features(val_domains, use_state_cache=True)

    clf1 = Tier1Classifier()
    clf2 = Tier2Classifier()
    assert clf1.is_fitted, "Plaintext Tier-1 model is not fitted. Run prepare_and_train.py first."
    assert clf2.is_fitted, "Plaintext Tier-2 model is not fitted. Run prepare_and_train.py first."

    # --- Accuracy metrics on all 5,000 held-out queries ---
    t0 = time.perf_counter()
    p1 = clf1._model.predict_proba(X1_val)[:, 1]
    t1_batch_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    p2 = clf2._model.predict_proba(X2_val)[:, 1]
    t2_batch_ms = (time.perf_counter() - t0) * 1000.0

    fast_track = p1 >= cfg.tier1.p_fasttrack_min
    suspicious = (p1 >= cfg.tier1.p_benign_max) & (~fast_track)
    combined = (fast_track | (suspicious & (p2 >= 0.50))).astype(int)

    # --- Single-packet latency on real held-out domains ---
    rng = np.random.default_rng(seed=42)
    sample_idx = rng.integers(0, len(val_domains), size=n_latency_samples)
    warmup = min(500, len(val_domains))
    for i in range(warmup):
        clf1.predict_proba(extract_stateless_features(str(val_domains[i]), "A"))

    feat_lat, inf_lat, e2e_lat = [], [], []
    for idx in sample_idx:
        q = str(val_domains[idx])
        t0 = time.perf_counter()
        feat = extract_stateless_features(q, "A")
        t1 = time.perf_counter()
        clf1.predict_proba(feat)
        t2 = time.perf_counter()
        feat_lat.append((t1 - t0) * 1000.0)
        inf_lat.append((t2 - t1) * 1000.0)
        e2e_lat.append((t2 - t0) * 1000.0)

    # --- Tier-2 + TreeSHAP latency on real validation events ---
    t2_shap_lat, t2_noshap_lat = [], []
    t2_sample_idx = rng.choice(len(X2_val), size=min(500, len(X2_val)), replace=False)
    for idx in t2_sample_idx:
        feat = {k: float(X2_val[idx, j]) for j, k in enumerate(T2_FEATURES)}
        event = {"stateful_features": feat, "event_id": "bench", "tier2_mode": "TRIAGE"}
        t0 = time.perf_counter()
        res = clf2.evaluate(event)
        dt = (time.perf_counter() - t0) * 1000.0
        if res.get("shap_attributions"):
            t2_shap_lat.append(dt)
        else:
            t2_noshap_lat.append(dt)

    feat_arr = np.array(feat_lat)
    inf_arr = np.array(inf_lat)
    e2e_arr = np.array(e2e_lat)
    shap_arr = np.array(t2_shap_lat) if t2_shap_lat else np.array([0.0])
    noshap_arr = np.array(t2_noshap_lat) if t2_noshap_lat else np.array([0.0])

    return {
        "dataset": "saurabhshahane/dns-tunneling-queries-classification (validating.csv)",
        "n_test": int(len(y_val)),
        "accuracy": {
            "tier1_50": _calc_metrics(y_val, (p1 >= 0.50).astype(int)),
            "tier1_triage": _calc_metrics(y_val, (p1 >= cfg.tier1.p_benign_max).astype(int)),
            "tier2": _calc_metrics(y_val, (p2 >= 0.50).astype(int)),
            "combined_two_tier": _calc_metrics(y_val, combined),
        },
        "latency_tier1": {
            "feature_extraction_median_ms": float(np.median(feat_arr)),
            "feature_extraction_mean_ms": float(np.mean(feat_arr)),
            "inference_median_ms": float(np.median(inf_arr)),
            "inference_mean_ms": float(np.mean(inf_arr)),
            "e2e_median_ms": float(np.median(e2e_arr)),
            "e2e_mean_ms": float(np.mean(e2e_arr)),
            "e2e_p99_ms": float(np.percentile(e2e_arr, 99)),
            "unbatched_qps": float(1000.0 / max(1e-9, np.mean(e2e_arr))),
            "batched_qps": float(len(y_val) / max(1e-9, t1_batch_ms / 1000.0)),
        },
        "latency_tier2": {
            "with_treeshap_count": len(t2_shap_lat),
            "with_treeshap_median_ms": float(np.median(shap_arr)),
            "with_treeshap_p99_ms": float(np.percentile(shap_arr, 99)),
            "without_treeshap_count": len(t2_noshap_lat),
            "without_treeshap_median_ms": float(np.median(noshap_arr)),
            "batched_eps": float(len(y_val) / max(1e-9, t2_batch_ms / 1000.0)),
        },
    }


def benchmark_cira_doh(n_latency_samples: int = 2_000) -> Dict[str, Any]:
    """
    Benchmark CIRA-CIC-DoHBrw-2020 Two-Tier DoH pipeline on all 128,000
    held-out DoH flows (zero overlap with 140,661 training flows).
    """
    splits = load_cira_splits()
    clf1 = CiraTier1Classifier(DEFAULT_CIRA_T1_MODEL)
    clf2 = CiraTier2Classifier(DEFAULT_CIRA_T2_MODEL)

    if not clf1.is_fitted:
        clf1.train(splits["X1_train"], splits["y_train"])
        clf1.save_model(DEFAULT_CIRA_T1_MODEL)
    if not clf2.is_fitted:
        clf2.train(splits["X2_train"], splits["y_train"])
        clf2.save_model(DEFAULT_CIRA_T2_MODEL)

    eval_res = evaluate_cira_models(clf1, clf2, splits)

    # Single-flow latency on real held-out CIRA flows
    X1_te = splits["X1_test"]
    X2_te = splits["X2_test"]
    rng = np.random.default_rng(seed=42)
    sample_idx = rng.choice(len(X1_te), size=min(n_latency_samples, len(X1_te)), replace=False)

    for i in range(min(100, len(X1_te))):
        clf1.predict_proba(X1_te[i])

    t1_single_lat = []
    for idx in sample_idx:
        row = X1_te[idx]
        t0 = time.perf_counter()
        clf1.predict_proba(row)
        t1_single_lat.append((time.perf_counter() - t0) * 1000.0)

    t2_shap_lat, t2_noshap_lat = [], []
    t2_idx = rng.choice(len(X2_te), size=min(500, len(X2_te)), replace=False)
    for idx in t2_idx:
        row = X2_te[idx]
        t0 = time.perf_counter()
        res = clf2.evaluate_single(row, compute_shap=True)
        dt = (time.perf_counter() - t0) * 1000.0
        if res["shap_attributions"]:
            t2_shap_lat.append(dt)
        else:
            t2_noshap_lat.append(dt)

    t1_arr = np.array(t1_single_lat)
    shap_arr = np.array(t2_shap_lat) if t2_shap_lat else np.array([0.0])
    noshap_arr = np.array(t2_noshap_lat) if t2_noshap_lat else np.array([0.0])

    return {
        "dataset": "CIRA-CIC-DoHBrw-2020 (dhoogla/cicdohbrw2020 L2-BenignDoH-MaliciousDoH.parquet)",
        **eval_res,
        "latency_tier1": {
            "single_flow_median_ms": float(np.median(t1_arr)),
            "single_flow_mean_ms": float(np.mean(t1_arr)),
            "single_flow_p99_ms": float(np.percentile(t1_arr, 99)),
            "unbatched_qps": float(1000.0 / max(1e-9, np.mean(t1_arr))),
            "batched_qps": eval_res["batch_throughput"]["tier1_qps"],
        },
        "latency_tier2": {
            "with_treeshap_count": len(t2_shap_lat),
            "with_treeshap_median_ms": float(np.median(shap_arr)),
            "with_treeshap_p99_ms": float(np.percentile(shap_arr, 99)),
            "without_treeshap_count": len(t2_noshap_lat),
            "without_treeshap_median_ms": float(np.median(noshap_arr)),
            "batched_eps": eval_res["batch_throughput"]["tier2_eps"],
        },
    }


if __name__ == "__main__":
    print("=" * 70)
    print("1. CIRA-CIC-DoHBrw-2020 REAL BENCHMARK (N = 128,000 HELD-OUT FLOWS)")
    print("=" * 70)
    cira_res = benchmark_cira_doh()
    print(json.dumps(cira_res, indent=2))

    print("\n" + "=" * 70)
    print("2. PLAINTEXT DNS REAL BENCHMARK (N = 5,000 HELD-OUT QUERIES)")
    print("=" * 70)
    dns_res = benchmark_plaintext_dns()
    print(json.dumps(dns_res, indent=2))
