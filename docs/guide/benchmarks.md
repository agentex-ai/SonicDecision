# Benchmarks & Latency

All results below are measured on the **full un-subsampled `24,245`-item Original Jev benchmark** plus a **`600`-item strictly-unseen OOD suite** (`SST-2`, `DBpedia-14`, `RTE`) with **zero test or OOD leakage**.

## Full Matrix Overview

![SonicDecision 3-Tier Benchmark Matrix](/assets/product_benchmark.png)

## Radar & Pareto Frontier

![SonicDecision vs Original Jev Radar](/assets/sonicdecision_vs_jev114_radar.png)

![SonicDecision Pareto Frontier](/assets/sonicdecision_pareto.png)

## Per-Suite Accuracy Breakdown (`24,245` Items)

| Suite | Items | Original Jev | SonicDecision-Nano | SonicDecision-Pro ★ | SonicDecision-Ultra 🔥 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AG News** | 7,600 | 91.6% | 92.76% | 93.14% | **94.09%** |
| **Banking77** | 3,080 | 89.2% | 91.45% | **93.50%** | 93.30% |
| **MASSIVE 1.1 (EN+ZH)** | 5,948 | 78.4% | 84.16% | 82.90% | **86.68%** |
| **DAIR Emotion** | 2,000 | 70.1% | 74.05% | 79.80% | **87.10%** |
| **RAGTruth** | 2,700 | 64.8% | 63.63% | **73.70%** | 69.04% |
| **BBH (Symbolic + Hybrid)** | 687 | 80.5% | 85.90% | **87.48%** | 86.03% |
| **Financial PhraseBank** | 506 | 62.1% | 65.61% | 69.57% | **80.04%** *(0-shot)* |
| **WinoGrande** *(→ S2)* | 1,267 | 50.2% | 49.41% *(93.4% → S2)* | 50.35% *(99.6% → S2)* | **61.40%** *(0-shot)* |
| **JudgeBench** *(→ S2)* | 350 | 53.7% | 57.43% *(100% → S2)* | **58.57%** | 54.57% |
| **JevBench-111** *(Hyb S2)* | 111 | 72.1% | **82.0%** | **82.0%** | **82.0%** |
| **Full 24,245 Total (Hyb)** | **24,245** | `79.3%` | **`82.11%`** | **`83.75%`** | **`85.95%`** |

## Strictly-Unseen OOD (`600` Items)

| Tier | SST-2 (`200`) | DBpedia-14 (`200`) | RTE (`200`) | OOD Total (`600`) |
| :--- | :---: | :---: | :---: | :---: |
| **SonicDecision-Nano** | 83.5% | 77.5% | 50.0% | **70.33%** (`422/600`) |
| **SonicDecision-Pro** ★ | 82.5% | 88.5% | 52.0% | **74.33%** (`446/600`) |
| **SonicDecision-Ultra** 🔥 | **92.0%** | **93.5%** | **77.5%** | **87.67%** (`526/600`) |

## Latency, Throughput & Calibration (A100-80GB, cached $Z_C$)

| Tier | `bs=1` P50 / P95 | `bs=32` Throughput | `T_opt` | `effective_tau` | `ECE-15` | `sel50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nano** | **`9.35 / 9.79 ms`** | **`3,567.4 QPS`** (`0.28 ms/q`) | `1.093` | `0.05465` | `0.0712` | `81.75%` |
| **Pro** ★ | **`11.48 / 11.79 ms`** *(compile)*<br>`61.52 / 63.17 ms` *(eager)* | **`527.9 QPS`** (`1.89 ms/q`) | `1.265` | `0.06325` | `0.0616` | **`89.96%`** |
| **Ultra** 🔥 | `40.83 / 43.53 ms` | **`785.9 QPS`** (`1.27 ms/q`) | `1.171` | `0.05855` | **`0.0599`** | `87.09%` |
