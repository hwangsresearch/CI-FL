# CI-FL: Cache-Inspired Federated Learning for Communication-Efficient Clinical Edge Systems

> **ICDM 2026 Submission**

CI-FL is a hierarchical federated learning framework that applies **cache memory principles** to manage LoRA-based model updates. Edge servers act as cache layers that selectively forward only *novel* updates to the central server, achieving **up to 97% communication reduction** with minimal performance loss.

```
 Client 1 ─┐                          
 Client 2 ─┼──▶ Edge Server (Cache) ──▶ Central Server
 Client 3 ─┘    Hit → local update        Global aggregation
                 Miss → forward to central  (only novel updates)
```

## Key Results

| Method | Mortality AUROC | Sepsis AUROC | Comm (MB) | Savings |
|--------|:-:|:-:|:-:|:-:|
| FedAvg | 0.8149 | 0.8304 | 14.06 | baseline |
| **CI-FL** | **0.8054** | **0.8311** | **4.39** | **69%** |
| **CI-FL + FedPAQ** | **0.8112** | **0.8289** | **0.37** | **97%** |

- CI-FL vs FedAvg: **no statistically significant difference** (paired t-test p=0.108)
- Validated on **2 datasets** (MIMIC-IV 74K + eICU-CRD 132K ICU stays)
- Compared against **12 baselines** (FedProx, Top-K, FedPAQ, PowerSGD, DGC, LAG, etc.)

## Project Structure

```
CI-FL/
├── src/                           # Core source code
│   ├── data/                      #   Data preprocessing pipeline
│   │   ├── extract_cohort.py      #     MIMIC-IV cohort extraction
│   │   ├── extract_vitals.py      #     Vital signs extraction
│   │   ├── extract_labs.py        #     Lab values extraction
│   │   ├── build_features.py      #     Feature merging + normalization
│   │   ├── build_labels.py        #     Label generation (mortality/sepsis)
│   │   ├── split_clients.py       #     FL client partitioning
│   │   ├── dataset.py             #     PyTorch Dataset/DataLoader
│   │   └── eicu/                  #     eICU-CRD pipeline (same structure)
│   ├── models/
│   │   ├── clinical_transformer.py #    ClinicalTransformer (d=128, 4 layers)
│   │   └── lora_wrapper.py        #    LoRA injection (r=4, alpha=16)
│   ├── fl/
│   │   ├── cache.py               #    ★ Cache mechanism (core contribution)
│   │   ├── client.py              #    FL client (local training)
│   │   ├── edge_server.py         #    Edge server with cache
│   │   ├── central_server.py      #    Central aggregation server
│   │   ├── orchestrator.py        #    3-tier training loop
│   │   ├── communication.py       #    LoRAUpdate protocol
│   │   └── baselines/             #    12 baseline implementations
│   │       ├── fedavg.py          #      FedAvg (McMahan et al., 2017)
│   │       ├── fedprox.py         #      FedProx (Li et al., 2020)
│   │       ├── hier_fedavg.py     #      Hierarchical FedAvg
│   │       ├── centralized.py     #      Centralized (upper bound)
│   │       ├── local_only.py      #      Local Only (lower bound)
│   │       ├── topk.py            #      Top-K Compression
│   │       ├── fedpaq.py          #      FedPAQ Quantization (Reisizadeh et al., 2020)
│   │       ├── powersgd.py        #      PowerSGD (Vogels et al., 2019)
│   │       ├── dgc.py             #      DGC (Lin et al., 2018)
│   │       └── lag.py             #      LAG (Chen et al., 2018)
│   ├── evaluation/                #    Metrics, comm tracking, cache stats
│   └── utils/                     #    Config, seed, logging
├── scripts/                       # Experiment scripts
│   ├── preprocess.py              #   MIMIC-IV preprocessing
│   ├── preprocess_eicu.py         #   eICU-CRD preprocessing
│   ├── run_full_experiment.py     #   Main experiment (CI-FL/FedAvg/Local)
│   ├── run_reinforcement_experiments.py  # Multi-seed + Top-K + cache analysis
│   ├── run_advanced_baselines.py  #   PowerSGD / DGC / LAG
│   ├── run_fedpaq_experiments.py  #   FedPAQ sweep
│   ├── run_cifl_fedpaq_hybrid.py  #   CI-FL + FedPAQ hybrid (97% savings)
│   ├── run_eicu_experiments.py    #   eICU cross-dataset validation
│   ├── run_cache_ablation.py      #   Cache component ablation
│   ├── run_lora_rank_sensitivity.py  # LoRA rank r={2,4,8,16}
│   ├── run_client_dropout.py      #   Client dropout robustness
│   ├── ...                        #   (and more experiment scripts)
│   └── generate_final_figures.py  #   Paper figure generation
├── additional_code/               # Additional experiments (external)
│   ├── data_processing/           #   Tabular & timeseries feature builders
│   ├── experiments/               #   Direction analysis, saturation, non-IID
│   ├── visualization/             #   Experiment-specific plots
│   └── utility/                   #   Data inspection & partition checks
├── configs/
│   └── default.yaml               # All hyperparameters
├── results/                       # Experiment results (JSON + figures)
├── docs/                          # Internal documentation
└── requirements.txt
```

## Requirements

- Python 3.12+
- PyTorch 2.11+ (CUDA 12.8)
- NVIDIA GPU with 8GB+ VRAM (experiments ran on RTX 5090 32GB)

```bash
conda create -n cifl python=3.12
conda activate cifl
pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

## Data Preparation

### MIMIC-IV v3.1

Requires [PhysioNet](https://physionet.org/) credentialed access.

```bash
# Place MIMIC-IV files in data/3.1/
python scripts/preprocess.py    # ~15 min
```

### eICU-CRD v2.0

```bash
python scripts/download_eicu.py --user YOUR_PHYSIONET_USER
python scripts/preprocess_eicu.py    # ~30 min
```

## Reproducing Results

### Main Experiments

```bash
# CI-FL / FedAvg / Local Only (single seed)
python -u scripts/run_full_experiment.py

# Multi-seed (3 seeds x 6 methods x 2 tasks)
python -u scripts/run_reinforcement_experiments.py

# FedPAQ baseline (s=4/8/16/32 + multi-seed)
python -u scripts/run_fedpaq_experiments.py

# Advanced baselines: PowerSGD / DGC / LAG
python -u scripts/run_advanced_baselines.py

# CI-FL + FedPAQ hybrid (97% savings)
python -u scripts/run_cifl_fedpaq_hybrid.py
```

### Cross-Dataset Validation (eICU)

```bash
python -u scripts/run_eicu_experiments.py
python -u scripts/run_tau_sensitivity_eicu.py
```

### Ablation Studies

```bash
python -u scripts/run_cache_ablation.py          # Distance metric / EMA / Eviction
python -u scripts/run_lora_rank_sensitivity.py    # LoRA rank r={2,4,8,16}
python -u scripts/run_client_dropout.py           # Dropout 0/10/20/30%
python -u scripts/run_100rounds_experiment.py     # Long-term convergence
python -u scripts/run_extra_seeds.py              # 5-seed extension
```

### Generate Paper Figures

```bash
python scripts/generate_final_figures.py
# Output: results/figures_final/
```

## Datasets

| Dataset | Source | Stays | Features | Tasks |
|---------|--------|-------|----------|-------|
| **MIMIC-IV v3.1** | [PhysioNet](https://physionet.org/content/mimiciv/3.1/) | 74,829 | 28 (24h hourly) | Mortality, Sepsis |
| **eICU-CRD v2.0** | [PhysioNet](https://physionet.org/content/eicu-crd/2.0/) | 132,611 | 28 (aligned) | Mortality, Sepsis |

## Model

**ClinicalTransformer** with LoRA adapters:
- Base: 550,401 parameters (4-layer Transformer, d=128, 4 heads)
- LoRA: 8,192 trainable parameters (1.5% of total, r=4, alpha=16)
- Targets: Q_proj + V_proj (8 injection points)

## Cache Mechanism

```
For each client update:
  1. Compute cosine distance to all cache entries
  2. If min_distance < tau (0.15):
       → Cache HIT: EMA update entry locally
  3. Else:
       → Cache MISS: Insert to cache + forward to central server
```

Key hyperparameters: `tau=0.15` (similarity threshold), `K=20` (cache capacity), `alpha=0.3` (EMA rate)

## Baselines Compared

| Category | Methods |
|----------|---------|
| Standard FL | FedAvg, FedProx, HierFedAvg |
| Sparsification | Top-K (10/30/50%), DGC |
| Quantization | FedPAQ (s=4/8/16/32) |
| Low-rank | PowerSGD (r=1/2/4) |
| Selective | LAG (xi=0.01/0.1/0.5) |
| Reference | Centralized (upper), Local Only (lower) |
| **Hybrid** | **CI-FL + FedPAQ (97% savings)** |

## Citation

```bibtex
@inproceedings{cifl2026,
  title={CI-FL: Cache-Inspired Federated Learning for Communication-Efficient Clinical Edge Systems},
  author={},
  booktitle={Proceedings of the IEEE International Conference on Data Mining (ICDM)},
  year={2026}
}
```

## License

This project is for academic research purposes. The datasets (MIMIC-IV, eICU-CRD) require separate PhysioNet credentials and data use agreements.
