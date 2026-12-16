"""
cira_pipeline.py — Vespera IDS
Real CIRA-CIC-DoHBrw-2020 (DoHBrw-2020) training, inference, TreeSHAP XAI,
and 128k-flow evaluation pipeline.

Dataset:
    dhoogla/cicdohbrw2020 -> L2-BenignDoH-MaliciousDoH.parquet
    268,661 real DoHLyzer flow records (Benign DoH from Chrome/Firefox vs.
    Malicious DoH tunneling from DNSCat2, Iodine, and dns2tcp).

Note on data modality:
    CIRA-CIC-DoHBrw-2020 captures encrypted DNS-over-HTTPS (DoH) HTTPS/TLS
    flow telemetry (29 DoHLyzer packet-length, inter-packet timing, RTT, and
    byte-rate statistics) rather than plaintext FQDN strings. Accordingly:
      - Tier-1 (Fast Flow Triage): 8 lightweight volume & packet-length stats,
        XGBoost (max_depth=4, n_estimators=50), dual-threshold router (0.70/0.92).
      - Tier-2 (Deep Flow Analysis + TreeSHAP): all 29 DoHLyzer flow features,
        XGBoost (max_depth=6, n_estimators=200), shap.TreeExplainer XAI.
"""

from __future__ import annotations

import logging
import os
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

try:
    import xgboost as xgb
    _XGB_AVAILABLE = True
except ImportError:  # pragma: no cover
    _XGB_AVAILABLE = False
    xgb = None  # type: ignore[assignment]

try:
    import shap  # type: ignore[import-untyped]
    _SHAP_AVAILABLE = True
except ImportError:  # pragma: no cover
    _SHAP_AVAILABLE = False
    shap = None  # type: ignore[assignment]

from config import get_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & feature definitions
# ---------------------------------------------------------------------------

CIRA_KAGGLE_DATASET = "dhoogla/cicdohbrw2020"
CIRA_PARQUET_FILENAME = "L2-BenignDoH-MaliciousDoH.parquet"
DEFAULT_CIRA_DIR = Path(os.environ.get("DNS_CIRA_DATA_DIR", "data/cira"))
DEFAULT_CIRA_T1_MODEL = Path(os.environ.get("DNS_CIRA_T1_MODEL", "models/xgboost_cira_tier1.json"))
DEFAULT_CIRA_T2_MODEL = Path(os.environ.get("DNS_CIRA_T2_MODEL", "models/xgboost_cira_tier2.json"))
CIRA_TEST_SIZE = 128_000
CIRA_SPLIT_SEED = 42

# 8 lightweight flow volume & packet-length features for fast inline Tier-1 triage
CIRA_TIER1_FEATURES: List[str] = [
    "Duration",
    "FlowBytesSent",
    "FlowSentRate",
    "FlowBytesReceived",
    "FlowReceivedRate",
    "PacketLengthMean",
    "PacketLengthVariance",
    "PacketLengthStandardDeviation",
]

# Full 29 DoHLyzer statistical flow features for Tier-2 deep analysis
CIRA_TIER2_FEATURES: List[str] = [
    "Duration",
    "FlowBytesSent",
    "FlowSentRate",
    "FlowBytesReceived",
    "FlowReceivedRate",
    "PacketLengthVariance",
    "PacketLengthStandardDeviation",
    "PacketLengthMean",
    "PacketLengthMedian",
    "PacketLengthMode",
    "PacketLengthSkewFromMedian",
    "PacketLengthSkewFromMode",
    "PacketLengthCoefficientofVariation",
    "PacketTimeVariance",
    "PacketTimeStandardDeviation",
    "PacketTimeMean",
    "PacketTimeMedian",
    "PacketTimeMode",
    "PacketTimeSkewFromMedian",
    "PacketTimeSkewFromMode",
    "PacketTimeCoefficientofVariation",
    "ResponseTimeTimeVariance",
    "ResponseTimeTimeStandardDeviation",
    "ResponseTimeTimeMean",
    "ResponseTimeTimeMedian",
    "ResponseTimeTimeMode",
    "ResponseTimeTimeSkewFromMedian",
    "ResponseTimeTimeSkewFromMode",
    "ResponseTimeTimeCoefficientofVariation",
]


# ---------------------------------------------------------------------------
# Dataset download & loading
# ---------------------------------------------------------------------------

def _safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    """Safely extract zip archive guarding against path traversal (Zip Slip)."""
    target_resolved = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (target_dir / member.filename).resolve()
            if not str(member_path).startswith(str(target_resolved)):
                raise ValueError(
                    f"Security: Zip traversal attempt detected in '{member.filename}'"
                )
        zf.extractall(target_dir)


def ensure_cira_dataset(cira_dir: Path = DEFAULT_CIRA_DIR) -> Path:
    """
    Locate or download CIRA-CIC-DoHBrw-2020 (L2-BenignDoH-MaliciousDoH.parquet).

    Checks:
      1. `cira_dir / L2-BenignDoH-MaliciousDoH.parquet`
      2. Kaggle API download (`dhoogla/cicdohbrw2020`) into `cira_dir`
    """
    cira_dir.mkdir(parents=True, exist_ok=True)
    target_parquet = cira_dir / CIRA_PARQUET_FILENAME
    if target_parquet.exists():
        return target_parquet

    # Check if a zip is already present
    zip_candidate = cira_dir / f"{CIRA_PARQUET_FILENAME}.zip"
    if not zip_candidate.exists():
        logger.info("Downloading %s/%s from Kaggle...", CIRA_KAGGLE_DATASET, CIRA_PARQUET_FILENAME)
        from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: PLC0415

        api = KaggleApi()
        api.authenticate()
        api.dataset_download_file(
            CIRA_KAGGLE_DATASET,
            file_name=CIRA_PARQUET_FILENAME,
            path=str(cira_dir),
        )

    for zpath in cira_dir.glob("*.zip"):
        _safe_extract_zip(zpath, cira_dir)

    if target_parquet.exists():
        return target_parquet

    matches = list(cira_dir.rglob(CIRA_PARQUET_FILENAME))
    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Could not locate {CIRA_PARQUET_FILENAME} in {cira_dir} after download."
    )


def load_cira_splits(
    parquet_path: Optional[Path] = None,
    test_size: int = CIRA_TEST_SIZE,
    random_state: int = CIRA_SPLIT_SEED,
) -> Dict[str, Any]:
    """
    Load CIRA-CIC-DoHBrw-2020 L2 parquet, verify zero duplicates, and build a
    deterministic stratified train / held-out test split (default: 128,000 test).
    """
    path = parquet_path or ensure_cira_dataset()
    df = pd.read_parquet(path)

    # Clean non-finite values and deduplicate to guarantee zero train/test overlap
    feature_cols = [c for c in CIRA_TIER2_FEATURES if c in df.columns]
    missing = set(CIRA_TIER2_FEATURES) - set(feature_cols)
    if missing:
        raise ValueError(f"CIRA dataset missing expected columns: {sorted(missing)}")

    df = df[feature_cols + ["Label"]].replace([np.inf, -np.inf], np.nan).dropna()
    dups_before = int(df.duplicated().sum())
    if dups_before > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    y_all = (df["Label"].astype(str).str.strip().str.lower() == "malicious").astype(int).values
    X2_all = df[CIRA_TIER2_FEATURES].values.astype(np.float32)
    X1_all = df[CIRA_TIER1_FEATURES].values.astype(np.float32)

    if test_size >= len(df):
        raise ValueError(f"Requested test_size={test_size} >= dataset size {len(df)}")

    indices = np.arange(len(df))
    idx_train, idx_test = train_test_split(
        indices,
        test_size=test_size,
        stratify=y_all,
        random_state=random_state,
    )

    return {
        "total_rows": len(df),
        "duplicates_removed": dups_before,
        "X1_train": X1_all[idx_train],
        "X1_test": X1_all[idx_test],
        "X2_train": X2_all[idx_train],
        "X2_test": X2_all[idx_test],
        "y_train": y_all[idx_train],
        "y_test": y_all[idx_test],
    }


# ---------------------------------------------------------------------------
# Classifiers
# ---------------------------------------------------------------------------

class CiraTier1Classifier:
    """Fast 8-feature CIRA-CIC-DoHBrw-2020 flow triage XGBoost classifier."""

    def __init__(self, model_path: Path = DEFAULT_CIRA_T1_MODEL) -> None:
        cfg = get_config().tier1
        self._model_path = model_path
        self._model = xgb.XGBClassifier(
            max_depth=cfg.xgb_max_depth,
            n_estimators=cfg.xgb_n_estimators,
            tree_method=cfg.xgb_tree_method,
            eval_metric="logloss",
            random_state=CIRA_SPLIT_SEED,
            verbosity=0,
        )
        if model_path.exists():
            self._model.load_model(str(model_path))

    @property
    def is_fitted(self) -> bool:
        return getattr(self._model, "_Booster", None) is not None

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        n_benign = int(np.sum(y == 0))
        n_malicious = int(np.sum(y == 1))
        # Only up-weight positives if malicious is the minority class
        spw = max(1.0, n_benign / max(1, n_malicious))
        self._model.set_params(scale_pos_weight=spw)
        self._model.fit(X, y)

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X)[:, 1]

    def predict_proba(self, x_row: np.ndarray) -> float:
        return float(self._model.predict_proba(x_row.reshape(1, -1))[0][1])

    def save_model(self, path: Optional[Path] = None) -> Path:
        out = path or self._model_path
        out.parent.mkdir(parents=True, exist_ok=True)
        self._model.save_model(str(out))
        return out


class CiraTier2Classifier:
    """Deep 29-feature CIRA-CIC-DoHBrw-2020 flow classifier with TreeSHAP XAI."""

    def __init__(self, model_path: Path = DEFAULT_CIRA_T2_MODEL) -> None:
        cfg = get_config().tier2
        self._model_path = model_path
        self._explainer: Optional[Any] = None
        self._model = xgb.XGBClassifier(
            max_depth=cfg.xgb_max_depth,
            n_estimators=cfg.xgb_n_estimators,
            tree_method=cfg.xgb_tree_method,
            eval_metric="logloss",
            random_state=CIRA_SPLIT_SEED,
            verbosity=0,
        )
        if model_path.exists():
            self._model.load_model(str(model_path))
            self._init_explainer()

    @property
    def is_fitted(self) -> bool:
        return getattr(self._model, "_Booster", None) is not None

    def _init_explainer(self) -> None:
        if self.is_fitted and _SHAP_AVAILABLE:
            self._explainer = shap.TreeExplainer(self._model)

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        self._model.fit(X, y)
        self._init_explainer()

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X)[:, 1]

    def evaluate_single(self, x_row: np.ndarray, compute_shap: bool = True) -> Dict[str, Any]:
        x2d = x_row.reshape(1, -1)
        score = float(self._model.predict_proba(x2d)[0][1])
        verdict = "VERIFIED_CRITICAL" if score >= 0.50 else "FALSE_POSITIVE_ANOMALY"
        attributions: List[Dict[str, Any]] = []
        if compute_shap and verdict == "VERIFIED_CRITICAL" and self._explainer is not None:
            sv = self._explainer.shap_values(x2d)
            vals = sv[1][0] if isinstance(sv, list) else sv[0]
            attributions = sorted(
                [
                    {
                        "feature": CIRA_TIER2_FEATURES[i],
                        "shap_value": float(vals[i]),
                        "raw_value": float(x2d[0][i]),
                    }
                    for i in range(len(CIRA_TIER2_FEATURES))
                ],
                key=lambda item: abs(item["shap_value"]),
                reverse=True,
            )[:5]
        return {
            "verdict": verdict,
            "tier2_score": score,
            "shap_attributions": attributions,
        }

    def save_model(self, path: Optional[Path] = None) -> Path:
        out = path or self._model_path
        out.parent.mkdir(parents=True, exist_ok=True)
        self._model.save_model(str(out))
        return out


# ---------------------------------------------------------------------------
# Metrics & end-to-end CIRA evaluation
# ---------------------------------------------------------------------------

def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute precision, recall, FPR, F1, accuracy, and confusion counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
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


def evaluate_cira_models(
    clf1: CiraTier1Classifier,
    clf2: CiraTier2Classifier,
    splits: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate CIRA Tier-1, Tier-2, and the dual-threshold Two-Tier Router on
    the 128,000 held-out CIRA-CIC-DoHBrw-2020 test flows.
    """
    cfg_t1 = get_config().tier1
    X1_te = splits["X1_test"]
    X2_te = splits["X2_test"]
    y_te = splits["y_test"]

    t0 = time.perf_counter()
    p1 = clf1.predict_proba_batch(X1_te)
    t1_batch_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    p2 = clf2.predict_proba_batch(X2_te)
    t2_batch_ms = (time.perf_counter() - t0) * 1000.0

    # Dual-threshold routing logic matching router.py:
    # - P_T1 >= p_fasttrack_min (0.92): FAST_TRACK immediate alert
    # - p_benign_max (0.70) <= P_T1 < 0.92: SUSPICIOUS -> verified by Tier-2 (P_T2 >= 0.50)
    # - P_T1 < 0.70: BENIGN dismissed
    fast_track = p1 >= cfg_t1.p_fasttrack_min
    suspicious = (p1 >= cfg_t1.p_benign_max) & (~fast_track)
    combined_preds = (fast_track | (suspicious & (p2 >= 0.50))).astype(int)

    return {
        "n_test": int(len(y_te)),
        "n_train": int(len(splits["y_train"])),
        "test_malicious": int(np.sum(y_te == 1)),
        "test_benign": int(np.sum(y_te == 0)),
        "tier1_50": compute_classification_metrics(y_te, (p1 >= 0.50).astype(int)),
        "tier1_triage": compute_classification_metrics(y_te, (p1 >= cfg_t1.p_benign_max).astype(int)),
        "tier2": compute_classification_metrics(y_te, (p2 >= 0.50).astype(int)),
        "combined_two_tier": compute_classification_metrics(y_te, combined_preds),
        "routing_counts": {
            "benign_dismissed": int(np.sum(p1 < cfg_t1.p_benign_max)),
            "suspicious_to_tier2": int(np.sum(suspicious)),
            "fast_track_alerts": int(np.sum(fast_track)),
        },
        "batch_throughput": {
            "tier1_batch_ms": float(t1_batch_ms),
            "tier1_qps": float(len(y_te) / max(1e-9, t1_batch_ms / 1000.0)),
            "tier2_batch_ms": float(t2_batch_ms),
            "tier2_eps": float(len(y_te) / max(1e-9, t2_batch_ms / 1000.0)),
        },
    }


def train_and_evaluate_cira(save_models: bool = True) -> Dict[str, Any]:
    """End-to-end CIRA-CIC-DoHBrw-2020 training and 128k held-out evaluation."""
    if not _XGB_AVAILABLE:
        raise RuntimeError("xgboost is required for CIRA pipeline.")

    splits = load_cira_splits()
    clf1 = CiraTier1Classifier(model_path=Path("models/__unloaded_t1__.json"))
    clf2 = CiraTier2Classifier(model_path=Path("models/__unloaded_t2__.json"))

    clf1.train(splits["X1_train"], splits["y_train"])
    clf2.train(splits["X2_train"], splits["y_train"])

    if save_models:
        clf1.save_model(DEFAULT_CIRA_T1_MODEL)
        clf2.save_model(DEFAULT_CIRA_T2_MODEL)

    metrics = evaluate_cira_models(clf1, clf2, splits)
    return {
        "splits": splits,
        "clf1": clf1,
        "clf2": clf2,
        "metrics": metrics,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    res = train_and_evaluate_cira(save_models=True)
    m = res["metrics"]
    print(f"CIRA-CIC-DoHBrw-2020 (N_train={m['n_train']:,}, N_test={m['n_test']:,})")
    print("  Tier-1 (@0.70)     :", m["tier1_triage"])
    print("  Tier-2 (@0.50)     :", m["tier2"])
    print("  Combined Two-Tier  :", m["combined_two_tier"])
    print("  Routing Breakdown  :", m["routing_counts"])
    print("  Batch Throughput   :", m["batch_throughput"])
