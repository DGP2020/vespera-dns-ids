# Vespera IDS — DNS Tunneling Detector 🛡️

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://vespera.streamlit.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

> **🚀 Live Interactive Demo:** [https://vespera.streamlit.app](https://vespera.streamlit.app)

A production-grade, two-tier intrusion detection system that catches DNS tunneling attacks in real time using **XGBoost classifiers**, **stateful windowed feature extraction**, **TreeSHAP explainable AI (XAI)**, and an interactive **Streamlit web dashboard**.

Built as a portfolio project demonstrating applied machine learning in network security, resilient systems design, and clean Python engineering.

---

## 🚀 Live Demo & Interactive Web Dashboard

Test the ML models directly in your browser without local setup:
👉 **[https://vespera.streamlit.app](https://vespera.streamlit.app)**
<img width="1920" height="912" alt="image" src="https://github.com/user-attachments/assets/390b1f5c-d725-41ad-8995-439b32cf8951" />
<img width="1905" height="865" alt="image" src="https://github.com/user-attachments/assets/8ec80e81-452c-4741-b592-7afbeec9e1c8" />
<img width="1920" height="912" alt="image" src="https://github.com/user-attachments/assets/29ee5519-1294-4928-9831-e7ad76cf6aec" />
<img width="1868" height="867" alt="image" src="https://github.com/user-attachments/assets/8d964de9-5b70-4c54-9b1b-d614f02e4e96" />

### Features of the Web Dashboard:
- **Interactive Domain Tester:** Enter any FQDN (e.g., `google.com` or `a1b2c3d4.evil.com`) and DNS record type (`A`, `TXT`, `CNAME`).
- **Tier-1 Fast Triage Score:** Real-time probability scoring based on stateless features (entropy, length, subdomain count, numeric-to-alpha ratio).
- **Tier-2 Deep Analysis:** Stateful sliding window analysis evaluating payload variance, N-gram transition KL-divergence, and client IP concurrency.
- **TreeSHAP Explainable AI:** Detailed breakdown of feature attribution scores showing *why* a domain was flagged.
- **Interactive Presets:** Quickly switch between normal traffic presets and simulated DNS tunneling attacks.

---

## 🏛️ System Architecture

```
[ DNS Traffic / Simulated Queries ]
                 │
                 ▼
┌─────────────────────────────────────────────────────┐
│  Tier-1: Fast Inline Triage   (≤ 1.5 ms / packet)  │
│  • 4 stateless features (entropy, length, etc.)     │
│  • XGBoost (max_depth=4, n_estimators=50)           │
│  • Dual-threshold router (0.70 / 0.92)              │
└──────────────┬──────────────────────┬───────────────┘
               │ SUSPICIOUS           │ FAST_TRACK (≥0.92)
               ▼                      ▼
     ┌──────────────────┐    ┌─────────────────────┐
     │  Async Queue     │    │  Immediate SOC Alert │
     │  (MemoryQueue /  │    │  + async audit copy │
     │   Redis)         │    └─────────────────────┘
     └────────┬─────────┘
              ▼
┌─────────────────────────────────────────────────────┐
│  Tier-2: Stateful Deep Analysis  (≤ 200 ms)         │
│  • 4 stateful features from 30-s sliding window     │
│  • XGBoost (max_depth=6, n_estimators=200)          │
│  • TreeSHAP explainability (async, off hot path)    │
└──────────────┬──────────────────────────────────────┘
               │ VERIFIED_CRITICAL
               ▼
┌─────────────────────────────────────────────────────┐
│  SOC Alert Dispatcher & Interactive Streamlit App   │
│  • SQLite WAL buffer (survives restarts)            │
│  • Exponential backoff + circuit breaker            │
│  • TreeSHAP XAI Feature Attribution Breakdown       │
└─────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

| Feature | Description |
|---|---|
| **Streamlit Web UI** | Live interactive browser demo hosted on Streamlit Cloud |
| **Tier-1 Classifier** | Stateless XGBoost model (`≤ 1.5 ms` latency budget, `≥ 50,000 QPS` target) |
| **Tier-2 Classifier** | Stateful 30-second sliding window XGBoost model (`≤ 200 ms`) |
| **TreeSHAP Explainable AI** | Per-alert Shapley feature attribution scores for analyst triage |
| **Dual-Threshold Routing** | Benign / Suspicious / Fast-Track routing (0.70 / 0.92 thresholds) |
| **SOC Alert Dispatcher** | SQLite WAL persistence, exponential backoff, circuit breaker, DLQ |
| **TUI & Web Dashboard** | Includes both a `rich` terminal UI and a modern Streamlit web dashboard |
| **Feedback Pipeline** | Daily JSONL logging $\rightarrow$ Hive-partitioned Parquet data lake |
| **Model Promotion Gate** | Automated performance validation + 48h shadow inference + atomic symlink swap |

---

## 📁 Project Structure

```
vespera_ids/
├── app.py                 # Streamlit web dashboard (entry point for cloud deployment)
├── config.py              # Configuration constants & environment variable overrides
├── tier1_triage.py        # Tier-1 stateless features, XGBoost classifier, benchmark
├── tier2_analysis.py      # Tier-2 stateful features, classifier, TreeSHAP engine
├── cira_pipeline.py       # CIRA-CIC-DoHBrw-2020 (128k held-out DoH flows) pipeline
├── prepare_and_train.py   # Leak-free training & golden validation builder
├── measure_benchmarks.py  # Reproducible latency & real-dataset accuracy benchmarks
├── state_cache.py         # 30-second sliding window state cache
├── router.py              # Dual-threshold routing logic
├── packet_capture.py      # Scapy capture loop (Tier-1 entry point)
├── queue_broker.py        # Abstract BaseQueueBroker interface
├── memory_queue.py        # In-process multiprocessing.Queue provider
├── redis_queue.py         # Redis LIST provider (distributed scaling)
├── alert_storage.py       # SQLite WAL alert buffer + DLQ
├── alert_dispatcher.py    # HTTP webhook dispatcher, circuit breaker, backoff
├── dashboard.py           # Rich terminal dashboard
├── feedback_logger.py     # Daily JSONL feedback logger
├── parquet_lake.py        # Parquet ingestion pipeline & CLI
├── model_promotion.py     # Performance gate, shadow inference & model swap
├── models/                # Trained XGBoost model artifacts (.json)
└── requirements.txt       # Production dependencies
```

---

## 🛠️ Local Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/vespera-dns-ids.git
cd vespera-dns-ids
```

### 2. Create a virtual environment
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
# source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Web Dashboard locally
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### 5. Run the Terminal (TUI) Dashboard
```bash
python dashboard.py
```

---

## 💡 Key Design Decisions

- **Why a Two-Tier Architecture?**
  Single-tier line-rate classifiers face a strict precision vs. recall trade-off. Tier-1 processes hot-path DNS packets in `≤1.5ms` to maximize recall. Tier-2 processes windowed state asynchronously in `≤200ms` to maximize precision without blocking packet ingestion.

- **Why XGBoost over Deep Learning?**
  Tree ensembles are deterministic, offer low latency without GPU scheduling overhead, and support fast exact calculation of TreeSHAP values.

- **Why TreeSHAP?**
  Security Analysts need to know *why* an anomaly was flagged. TreeSHAP computes exact Shapley values, highlighting whether entropy, payload variance, or character N-gram divergence caused the alert.

---

## 📊 Empirical Benchmarks & Measured Results

All metrics below are reproducibly measured by running `python prepare_and_train.py` followed by `python measure_benchmarks.py` with **zero synthetic accuracy data** and **zero label leakage**:

1. **CIRA-CIC-DoHBrw-2020 (`dhoogla/cicdohbrw2020`, `L2-BenignDoH-MaliciousDoH.parquet`):** $268{,}661$ unique DoHLyzer DoH flows ($140{,}661$ train / **$128{,}000$ stratified held-out test flows**: $118{,}889$ malicious from `dnscat2`, `iodine`, `dns2tcp`, and $9{,}111$ benign from Chrome/Firefox). Because CIRA-CIC-DoHBrw-2020 captures encrypted DNS-over-HTTPS flow telemetry rather than plaintext query strings, `cira_pipeline.py` evaluates Vespera's Two-Tier architecture over DoHLyzer flow statistics (8 fast volume/length features at Tier-1; all 29 statistical flow features + TreeSHAP at Tier-2).
2. **Plaintext DNS Tunneling (`saurabhshahane/dns-tunneling-queries-classification`):** $15{,}000$ training queries (`training.csv`) and **$5{,}000$ disjoint held-out queries** (`validating.csv`, $0$ query overlap). Tier-2 stateful `payload_variance` is computed strictly from unlabeled `StateCache` sliding-window replay and character N-gram KL-divergence without touching labels.

### 🎯 Detection Accuracy (Held-Out Evaluation)

#### CIRA-CIC-DoHBrw-2020 ($N = 128{,}000$ Held-Out DoH Flows)

| Metric | Tier-1 (8 Flow Features @ $\tau=0.70$) | Tier-2 (29 Flow Features @ $\tau=0.50$) | Combined Two-Tier Router ($0.70 / 0.92$) |
|---|:---:|:---:|:---:|
| **Precision** | $99.72\%$ | **$99.999\%$** ($100.0\%$) | **$99.90\%$** |
| **Recall (Detection Rate)** | **$99.71\%$** ($99.86\%$ @ $\tau=0.50$) | **$99.99\%$** | **$99.71\%$** |
| **False Positive Rate (FPR)** | $3.68\%$ | **$0.01\%$** ($1 / 9{,}111$) | $1.24\%$ |
| **F1-Score** | $99.72\%$ | **$100.00\%$** | **$99.81\%$** |

#### Plaintext DNS Tunneling ($N = 5{,}000$ Disjoint Held-Out FQDN Queries)

| Metric | Tier-1 (4 Stateless Features @ $\tau=0.70$) | Tier-2 (8 Windowed Features @ $\tau=0.50$) | Combined Two-Tier Router ($0.70 / 0.92$) |
|---|:---:|:---:|:---:|
| **Precision** | $99.90\%$ | **$99.95\%$** | $99.90\%$ |
| **Recall (Detection Rate)** | **$100.00\%$** | **$100.00\%$** | **$100.00\%$** |
| **False Positive Rate (FPR)** | $0.40\%$ | **$0.20\%$** | $0.40\%$ |
| **F1-Score** | $99.95\%$ | **$99.98\%$** | $99.95\%$ |

### ⏱️ Measured Latency & Throughput Profile

| Pipeline Stage | Subsystem | Latency SLA Budget | Measured Python Prototype (Median) | Batched Throughput |
|---|---|---:|---:|---:|
| **Plaintext Tier-1 Feature Extraction** | Stateless 4-feature extraction | $\le 0.50\text{ ms}$ | **$0.12\text{ ms}$** ($117\,\mu\text{s}$) | — |
| **Plaintext Tier-1 End-to-End** | Feature extraction + XGBoost ($50$ trees, depth $4$) | $\le 1.50\text{ ms}$ | $2.04\text{ ms}$ (unbatched Python FFI) | **$1{,}156{,}096\text{ QPS}$** |
| **Plaintext Tier-2 + TreeSHAP** | 8-feature scoring + `TreeExplainer` | $\le 200.0\text{ ms}$ | **$6.41\text{ ms}$** ($2.56\text{ ms}$ w/o SHAP) | **$786{,}139\text{ EPS}$** |
| **CIRA Tier-1 Flow Triage** | 8-feature flow XGBoost ($50$ trees, depth $4$) | $\le 1.50\text{ ms}$ | $2.37\text{ ms}$ (unbatched Python FFI) | **$1{,}541{,}691\text{ QPS}$** |
| **CIRA Tier-2 + TreeSHAP** | 29-feature flow XGBoost + `TreeExplainer` | $\le 200.0\text{ ms}$ | **$7.49\text{ ms}$** ($2.31\text{ ms}$ w/o SHAP) | **$679{,}064\text{ EPS}$** |

> **Architectural & Performance Context:**
> - **Unbatched Python FFI vs. Batched/Native Throughput:** Per-call `2.04–2.37 ms` median single-sample latency in pure Python is dominated by CPython/XGBoost ctypes wrapper overhead on 1-row `DMatrix` allocations. Across batched matrices (`128k` CIRA flows in `83.0 ms`, `5k` DNS queries in `4.3 ms`), XGBoost sustains **$679\text{k}–1.54\text{M}\text{ QPS}$**.
> - **TreeSHAP Explainability:** Asynchronous Shapley attributions execute completely off the hot path in **$6.41–7.49\text{ ms}$** median ($58.6\text{ ms}$ p99 on plaintext DNS), well within the $200\text{ ms}$ Tier-2 SLA.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
