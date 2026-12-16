"""
prepare_and_train.py — Vespera IDS
Reproducible, leak-free training & golden validation pipeline for both:
  1. Plaintext DNS FQDN classifiers (Tier-1 & Tier-2) on
     `saurabhshahane/dns-tunneling-queries-classification`
     (15,000 training queries -> 5,000 disjoint held-out validation queries).
  2. Encrypted DoH flow classifiers on `CIRA-CIC-DoHBrw-2020`
     (`dhoogla/cicdohbrw2020`, 140,661 training flows -> 128,000 held-out test flows).

Key correctness guarantees:
  - ZERO label leakage: Tier-2 stateful features are computed strictly from
    the query string and unlabeled StateCache sliding windows, never from `y`.
  - Disjoint evaluation: `data/golden_validation.parquet` is built exclusively
    from `validating.csv` (never from `training.csv`).
"""

from __future__ import annotations

import argparse
import logging
import zipfile
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from config import get_config
from state_cache import StateCache
from tier1_triage import (
    FEATURE_NAMES as T1_FEATURES,
    Tier1Classifier,
    extract_stateless_features,
)
from tier2_analysis import (
    FEATURE_NAMES as T2_FEATURES,
    Tier2Classifier,
    extract_parent_domain,
    extract_stateful_features,
)

logger = logging.getLogger(__name__)


def get_kaggle_api():
    """Authenticate and return Kaggle API instance."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: PLC0415
        api = KaggleApi()
        api.authenticate()
        return api
    except Exception as exc:
        print(f"Kaggle API authentication error: {exc}")
        return None


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    """Safely extract zip archive guarding against path traversal (Zip Slip)."""
    target_resolved = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (target_dir / member.filename).resolve()
            if not str(member_path).startswith(str(target_resolved)):
                raise ValueError(
                    f"Security: Zip traversal attempt detected in member '{member.filename}'"
                )
        zf.extractall(target_dir)


def download_plaintext_dataset(target_dir: Path) -> Tuple[Path, Path]:
    """
    Locate or download `saurabhshahane/dns-tunneling-queries-classification`
    and return `(training_csv, validating_csv)`.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    train_csv = target_dir / "training.csv"
    val_csv = target_dir / "validating.csv"

    if not (train_csv.exists() and val_csv.exists()):
        dataset_ref = "saurabhshahane/dns-tunneling-queries-classification"
        print(f"Downloading dataset '{dataset_ref}' from Kaggle...")
        api = get_kaggle_api()
        if api is not None:
            try:
                api.dataset_download_files(dataset_ref, path=str(target_dir), unzip=False)
                print("Download completed via Kaggle API.")
            except Exception as exc:
                print(f"Kaggle API download failed ({exc}). Checking local files...")

        for zpath in target_dir.glob("*.zip"):
            try:
                _safe_extract_zip(zpath, target_dir)
            except Exception as exc:
                print(f"Zip extraction warning for {zpath.name}: {exc}")

    if not train_csv.exists():
        found = list(target_dir.rglob("*train*.csv"))
        if not found:
            found = list(target_dir.rglob("*.csv"))
        if not found:
            raise FileNotFoundError(f"No training CSV found in {target_dir}")
        train_csv = found[0]

    if not val_csv.exists():
        found = list(target_dir.rglob("*valid*.csv"))
        if not found:
            raise FileNotFoundError(f"No validating CSV found in {target_dir}")
        val_csv = found[0]

    return train_csv, val_csv


def _load_query_csv(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load a `(label, query_name)` CSV file into `(domains, labels)` arrays."""
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline().strip()

    first_cols = [c.strip().strip("\"'") for c in first_line.split(",")]
    has_header = any(
        c.lower() in ("domain", "query", "fqdn", "query_name", "label", "target", "class")
        for c in first_cols
    )

    if has_header:
        df = pd.read_csv(csv_path)
    else:
        df = pd.read_csv(csv_path, header=None)
        if df.shape[1] >= 2:
            df.columns = ["label", "query_name"] + [f"col_{i}" for i in range(2, df.shape[1])]
        else:
            df.columns = [f"col_{i}" for i in range(df.shape[1])]

    domain_col = None
    label_col = None
    for c in df.columns:
        cl = str(c).lower()
        if cl in ("domain", "query", "fqdn", "query_name", "url", "text"):
            domain_col = c
        if cl in ("label", "target", "class", "is_tunnel", "type", "category"):
            label_col = c

    if domain_col is None:
        domain_col = df.columns[1] if df.shape[1] > 1 else df.columns[0]
    if label_col is None:
        label_col = df.columns[0] if domain_col == df.columns[1] else df.columns[-1]

    raw_series = df[label_col]
    numeric_series = pd.to_numeric(raw_series, errors="coerce")
    if not numeric_series.isna().all():
        y = (numeric_series.fillna(0).values > 0).astype(int)
    else:
        y = np.array(
            [
                1
                if str(val).strip().lower()
                in ("1", "true", "malicious", "tunnel", "tunneling", "bad")
                else 0
                for val in raw_series
            ],
            dtype=int,
        )

    domains = df[domain_col].astype(str).to_numpy()
    return domains, y


def extract_plaintext_features(
    domains: np.ndarray,
    use_state_cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract Tier-1 (4-dim) and leak-free Tier-2 (8-dim) feature matrices from
    plaintext DNS query strings.

    Never reads ground-truth labels. When `use_state_cache=True`, replays queries
    sequentially through a fresh StateCache using neutral wire metadata
    (`record_type="A"`, `client_ip="0.0.0.0"`) so `payload_variance` reflects
    observed zone payload-length dynamics without label leakage.
    """
    cfg = get_config()
    cache = StateCache(cfg.tier2) if use_state_cache else None
    base_ts = 1_700_000_000.0

    t1_records = []
    t2_records = []

    for idx, domain_str in enumerate(domains):
        t1_feat = extract_stateless_features(str(domain_str))
        t1_records.append([t1_feat[k] for k in T1_FEATURES])

        if cache is not None:
            ts = base_ts + idx * 0.01
            parent = extract_parent_domain(t1_feat["query_name"])
            cache.update(
                parent_domain=parent,
                client_ip="0.0.0.0",
                record_type="A",
                payload_length=float(t1_feat["fqdn_length"]),
                ts=ts,
            )
            t2_feat = extract_stateful_features(
                base_features=t1_feat,
                state_cache=cache,
                parent_domain=parent,
                client_ip="0.0.0.0",
                ts=ts,
                cfg=cfg.tier2,
            )
        else:
            from tier2_analysis import compute_ngram_score  # noqa: PLC0415

            t2_feat = {
                "fqdn_length": t1_feat["fqdn_length"],
                "subdomain_count": t1_feat["subdomain_count"],
                "shannon_entropy": t1_feat["shannon_entropy"],
                "numeric_alpha_ratio": t1_feat["numeric_alpha_ratio"],
                "record_type_heterogeneity": 0.0,
                "payload_variance": 0.0,
                "ngram_transition_score": compute_ngram_score(
                    t1_feat["query_name"], n=cfg.tier2.ngram_size
                ),
                "unique_ip_concurrency": 1.0,
            }
        t2_records.append([t2_feat[k] for k in T2_FEATURES])

    return np.array(t1_records, dtype=np.float32), np.array(t2_records, dtype=np.float32)


def _summarize_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / max(1, fp + tn)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def train_plaintext_pipeline() -> dict:
    """Train & evaluate Tier-1 and Tier-2 on disjoint plaintext DNS splits."""
    cfg = get_config()
    raw_dir = Path("data/raw")
    train_csv, val_csv = download_plaintext_dataset(raw_dir)

    print(f"\nLoading plaintext DNS training CSV: {train_csv}")
    train_domains, y_train = _load_query_csv(train_csv)
    print(f"Training samples: {len(y_train)} (Benign: {np.sum(y_train == 0)}, Malicious: {np.sum(y_train == 1)})")

    print(f"Loading plaintext DNS validation CSV: {val_csv}")
    val_domains, y_val = _load_query_csv(val_csv)
    overlap = len(set(train_domains) & set(val_domains))
    print(f"Validation samples: {len(y_val)} (Benign: {np.sum(y_val == 0)}, Malicious: {np.sum(y_val == 1)}, overlap={overlap})")

    print("\nExtracting leak-free Tier-1 & Tier-2 features...")
    X1_train, X2_train = extract_plaintext_features(train_domains, use_state_cache=True)
    X1_val, X2_val = extract_plaintext_features(val_domains, use_state_cache=True)

    # Save Golden Validation Dataset strictly from held-out validating.csv
    golden_path = Path(cfg.promotion.golden_dataset_path)
    golden_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_df = pd.DataFrame(X2_val, columns=T2_FEATURES)
    parquet_df["label"] = y_val
    parquet_df["query_name"] = val_domains
    parquet_df.to_parquet(golden_path, index=False)
    print(f"Saved held-out Golden Validation Dataset to {golden_path} ({len(parquet_df)} rows).")

    # Train Tier-1 Model
    print("\n--- Training Plaintext Tier-1 Classifier ---")
    clf1 = Tier1Classifier()
    clf1.train(X1_train, y_train)
    t1_model_path = Path(cfg.tier1.model_symlink)
    clf1.save_model(t1_model_path)
    print(f"Saved Tier-1 Model to {t1_model_path}")

    # Train Tier-2 Model
    print("\n--- Training Plaintext Tier-2 Classifier ---")
    clf2 = Tier2Classifier()
    clf2.train(X2_train, y_train)
    t2_model_path = Path(cfg.tier2.model_symlink)
    clf2.save_model(t2_model_path)
    print(f"Saved Tier-2 Model to {t2_model_path}")

    # Held-out evaluation
    p1 = clf1._model.predict_proba(X1_val)[:, 1]
    p2 = clf2._model.predict_proba(X2_val)[:, 1]
    fast_track = p1 >= cfg.tier1.p_fasttrack_min
    suspicious = (p1 >= cfg.tier1.p_benign_max) & (~fast_track)
    combined = (fast_track | (suspicious & (p2 >= 0.50))).astype(int)

    metrics = {
        "tier1_50": _summarize_metrics(y_val, (p1 >= 0.50).astype(int)),
        "tier1_triage": _summarize_metrics(y_val, (p1 >= cfg.tier1.p_benign_max).astype(int)),
        "tier2": _summarize_metrics(y_val, (p2 >= 0.50).astype(int)),
        "combined_two_tier": _summarize_metrics(y_val, combined),
    }
    print("\n--- Plaintext Held-Out Validation Results (N=5,000) ---")
    for k, v in metrics.items():
        print(f"  {k:18s}: {v}")

    return metrics


def process_and_train(run_plaintext: bool = True, run_cira: bool = True) -> None:
    if run_plaintext:
        train_plaintext_pipeline()

    if run_cira:
        print("\n" + "=" * 60)
        print("TRAINING & EVALUATING CIRA-CIC-DoHBrw-2020 PIPELINE (128k TEST)")
        print("=" * 60)
        from cira_pipeline import train_and_evaluate_cira  # noqa: PLC0415

        cira_res = train_and_evaluate_cira(save_models=True)
        m = cira_res["metrics"]
        print(f"CIRA-CIC-DoHBrw-2020 (N_train={m['n_train']:,}, N_test={m['n_test']:,})")
        print("  Tier-1 (@0.70)    :", m["tier1_triage"])
        print("  Tier-2 (@0.50)    :", m["tier2"])
        print("  Combined Two-Tier :", m["combined_two_tier"])

    print("\n✅ Training pipeline completed successfully!")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train Vespera IDS plaintext DNS and CIRA DoH models.")
    parser.add_argument("--skip-cira", action="store_true", help="Skip CIRA-CIC-DoHBrw-2020 training.")
    parser.add_argument("--only-cira", action="store_true", help="Run only CIRA-CIC-DoHBrw-2020 training.")
    args = parser.parse_args()
    process_and_train(
        run_plaintext=not args.only_cira,
        run_cira=not args.skip_cira,
    )
