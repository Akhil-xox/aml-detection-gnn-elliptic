# 🔍 AML Detection on Heterogeneous Bitcoin Graphs

> Benchmarking Graph Neural Networks for Anti-Money Laundering on the Elliptic++ Dataset

---

## 📄 Paper

[Read the full paper (PDF)](./paper.pdf)

> *Anti-Money Laundering Detection on Heterogeneous Bitcoin Graphs Using Graph GPS Transformer*  
> Akhil K, Adnan Zeya, Dr. S. Babu — SRM Institute of Science and Technology, Chennai, 2026  
> *(Unpublished manuscript)*

---

## Overview

This project detects illicit Bitcoin transactions using Graph Neural Networks (GNNs) on the **Elliptic++ dataset** — a real-world, large-scale heterogeneous Bitcoin blockchain graph published at KDD 2023.

Four architectures are benchmarked in a controlled experiment: GCN, GraphSAGE, GATv2, and **Graph GPS Transformer** (our proposed model). The pipeline is designed to mirror real fraud-detection deployment conditions — no data leakage, no cherry-picked splits.

---

## Dataset — Elliptic++

| Property | Value |
|---|---|
| Transaction nodes | 203,769 |
| Features per transaction | 166 |
| Wallet-address nodes | 822,942 |
| Features per wallet | 56 |
| Edge types | 4 (Tx→Tx, Wallet→Wallet, Wallet→Tx, Tx→Wallet) |
| Timesteps | 49 (~2 weeks each) |
| Labels | Illicit / Licit / Unknown |

Source: [Elliptic++ (Poursafaei et al., KDD 2023)](https://arxiv.org/abs/2306.06108)

---

## Key Engineering Decisions

**1. Temporal train/val/test split (zero leakage)**
Random splits on time-series graphs cause future data to leak into training. We use a strict chronological split:

| Split | Timesteps |
|---|---|
| Train | 1 – 34 |
| Val | 35 – 39 |
| Test | 40 – 49 |

**2. Heterogeneous graph with all 4 edge types**
Rather than collapsing to a Tx→Tx homogeneous graph, we build a full `HeteroData` object preserving wallet-address relationships — critical structural information most prior work discards.

**3. Focal Loss for class imbalance**
The dataset has a ~9:1 licit:illicit ratio. We use Focal Loss (Lin et al., RetinaNet 2017) to down-weight easy licit examples and focus training on hard illicit cases, without oversampling.

**4. Validation-set threshold tuning**
Rather than using a hardcoded 0.5 decision threshold, we tune the classification threshold on the validation set to maximise F1 before evaluating on the test set.

**5. Degree-based Sinusoidal Positional Encoding**
Graph GPS requires positional encodings for its Transformer attention layer. Full RWPE is memory-prohibitive at 200K+ nodes; we use a lightweight degree-based sinusoidal PE as a practical substitute.

**6. GNNExplainer interpretability**
We run GNNExplainer on the best model to identify which node features and subgraph edges most influence illicit predictions.

---

## Model Architectures

| Model | Type | Graph |
|---|---|---|
| GCN | Homogeneous baseline | Tx→Tx only |
| GraphSAGE | Heterogeneous | All 4 edge types |
| GATv2 | Heterogeneous | All 4 edge types |
| **Graph GPS** | Heterogeneous + Transformer | All 4 edge types |

Graph GPS = SAGEConv (local message passing) + TransformerConv (global attention) + Positional Encoding

---

## Results

| Model | F1 | AUC-ROC | Threshold |
|---|---|---|---|
| GCN (Baseline) | 0.1385 | 0.5765 | 0.53 |
| GraphSAGE (Hetero) | 0.4267 | 0.7781 | 0.83 |
| GATv2 (Hetero) | 0.3234 | 0.7891 | 0.78 |
| **Graph GPS (Ours)** | **0.5020** | **0.8444** | 0.80 |

Graph GPS achieves the best F1 and AUC-ROC across all models. The large gap between the homogeneous GCN baseline and all heterogeneous models confirms that wallet-address relationships carry meaningful signal for illicit transaction detection.

---

## Project Structure

```
AML_GraphGPS_EllipticPP.ipynb   # Main notebook (15 sections)
paper.pdf                        # Research paper (IEEE-format, unpublished)
AML_GPS_Results/
├── results_summary.csv         # F1, AUC-ROC, threshold per model
├── learning_curves.png         # Train/val loss curves
├── confusion_matrices.png      # All 4 models
├── pr_curve.png                # Precision-recall curves
├── gnnexplainer_features.png   # Feature importance
├── eda_overview.png            # Dataset EDA
└── graph_gps_best.pt           # Saved GPS model weights
```

---

## Setup & Usage

This notebook runs on **Google Colab** (T4 GPU recommended — the full graph is ~200K nodes and exceeds 6GB VRAM on local GPUs).

**1. Install dependencies** (first cell — restart runtime after)
```bash
pip install torch-scatter torch-sparse torch-geometric
```

**2. Mount Google Drive** and set your dataset path:
```python
DATA_PATH = "/content/drive/MyDrive/Eliptic2 dataset/"
```

**3. Run all cells top to bottom.** Each section is self-contained with comments.

---

## References

- Poursafaei et al., *Elliptic++: Towards a Graph Dataset for Anti-Money Laundering in Bitcoin*, KDD 2023
- Rampasek et al., *Recipe for a General, Powerful, Scalable Graph Transformer (GPS)*, NeurIPS 2022
- Brody et al., *How Attentive are Graph Attention Networks? (GATv2)*, ICLR 2022
- Lin et al., *Focal Loss for Dense Object Detection (RetinaNet)*, ICCV 2017
- Weber et al., *Anti-Money Laundering in Bitcoin (Elliptic)*, KDD 2019

---

## Author

Akhil K — B.E. Computer Science, Chennai  
Minor research project · 2025–26
