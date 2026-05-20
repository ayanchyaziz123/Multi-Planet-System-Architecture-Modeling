# SysGNN: A Graph Neural Network Framework for Multi-Planet System Architecture Modeling

**Author:** Azizur Rahman — Indiana Wesleyan University  
**Dataset:** NASA Exoplanet Archive  
**Framework:** PyTorch Geometric

---

## Overview

SysGNN is a Graph Attention Network (GAT) framework that models multi-planet systems as graphs and classifies their orbital architecture. Each planetary system is represented as a graph where planets are nodes and orbital adjacency defines edges. The model jointly performs three tasks:

1. **Architecture classification** — categorizes systems into four classes
2. **Missing planet prediction** — scores orbital gaps for likely undetected companions
3. **JWST target ranking** — prioritizes systems for atmospheric characterization

---

## Architecture Classes

| Class | Definition |
|---|---|
| Hot Jupiter Dominated | Single massive planet (>100 M⊕) with period < 10 days |
| Compact Resonant Chain | ≥3 planets with ≥2 adjacent period ratios in the 1.3–2.2 window |
| Solar System Analog | Outer giant (>50 M⊕, period >300 days) with inner companions |
| Mixed / Unclassified | Systems not matching the above criteria |

---

## Model Architecture

```
Input: planet node features (6-dim) + edge features (2-dim) + system features (3-dim)
  │
  ├── GATConv(6  → 64, heads=4)  + BatchNorm + ELU + Dropout(0.3)
  ├── GATConv(256 → 64, heads=4)  + BatchNorm + ELU + Dropout(0.3)
  └── GATConv(256 → 64, heads=1)  + BatchNorm + ELU
        │
        ├── GlobalMeanPool → graph embedding (64-dim)
        │     + system features (st_teff, st_met, n_planets) → combined (67-dim)
        │
        ├── [Head 1] Classification  → 4 architecture classes
        ├── [Head 2] Missing planet  → edge-level binary score
        └── [Head 3] JWST priority   → system-level regression score

Trainable parameters: 97,382
```

---

## Node Features (per planet)

| Feature | Description | Transform |
|---|---|---|
| `pl_orbper` | Orbital period (days) | log1p |
| `pl_bmasse` | Planet mass (M⊕) | log1p |
| `pl_rade` | Planet radius (R⊕) | log1p |
| `pl_eqt` | Equilibrium temperature (K) | log1p |
| `pl_insol` | Insolation flux (S⊕) | log1p |
| `pl_orbeccen` | Orbital eccentricity | none |

All features are KNN-imputed (k=5) then StandardScaled. Transformers are fit on the training split only to prevent data leakage.

## Edge Features (between adjacent planets)

| Feature | Description |
|---|---|
| Δ log-period | Difference in scaled log orbital period |
| Δ log-mass | Difference in scaled log planetary mass |

## System-Level Features (graph-level)

| Feature | Description |
|---|---|
| `st_teff` | Stellar effective temperature (scaled) |
| `st_met` | Stellar metallicity (scaled) |
| `n_planets` | Planet multiplicity |

---

## Dataset

- **Source:** NASA Exoplanet Archive — Planetary Systems table (`ps`), default flag = 1
- **Query:** TAP/ADQL via `exoplanetarchive.ipac.caltech.edu`
- **Raw size:** 6,287 confirmed planets
- **After filtering** (multi-planet systems only, `sy_pnum ≥ 2`): 2,638 planets across 1,059 systems
- **Cached file:** `exoplanet_archive.csv`

### Missing Data (before imputation)

| Column | Missing |
|---|---|
| `pl_insol` | 82.8% |
| `st_lum` | 75.4% |
| `pl_eqt` | 74.5% |
| `pl_orbeccen` | 54.2% |
| `pl_bmasse` | 51.0% |

---

## Data Pipeline

```
Raw CSV
  └── Filter: sy_pnum ≥ 2
        └── Architecture labeling  (median-filled copy, raw physical thresholds)
              └── Hostname-level stratified split  (70 / 15 / 15)
                    └── log1p transform (skewed features)
                          └── KNNImputer  (fit on train only)
                                └── StandardScaler  (fit on train only)
                                      └── Build PyG graphs
                                            └── DataLoader (batch=32)
```

---

## Train / Val / Test Split

| Split | Systems | Planets (approx) |
|---|---|---|
| Train | ~736 | ~1,847 |
| Val | ~158 | ~397 |
| Test | ~158 | ~397 |

Split is performed at the **system (hostname) level** before any imputation or scaling to prevent leakage. Stratified by architecture class.

---

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| Per-Planet Random Forest (baseline) | ~66% | ~61% |
| System-Level MLP | 81.6% | 78.0% |
| GraphSAGE | 87.2% | 84.0% |
| **SysGNN (proposed)** | **see Fig 6** | **see Fig 6** |

> MLP and GraphSAGE values are illustrative benchmarks. SysGNN results are from the trained checkpoint `sysgnn_best.pt`.

---

## Output Figures

| File | Description |
|---|---|
| `fig1_architecture_distribution.png` | Bar + pie chart of class distribution |
| `fig2_period_mass_scatter.png` | Orbital period vs. mass by architecture |
| `fig3_system_properties.png` | Multiplicity, period ratios, temperature |
| `fig4_system_graphs.png` | Example graphs for 3 architecture types |
| `fig5_training_curves.png` | Train/val loss and accuracy over epochs |
| `fig6_confusion_matrix.png` | Confusion matrix on test set |
| `fig7_model_comparison.png` | Accuracy comparison across models |
| `fig8_roc_curves.png` | One-vs-rest ROC curves per class |
| `fig9_shap_attribution.png` | SHAP feature importance (RF baseline) |
| `fig10_missing_planet.png` | Orbital gap anomaly scores |
| `fig11_jwst_ranking.png` | Top 25 JWST priority systems |

---

## Requirements

```
python >= 3.10
torch >= 2.0
torch-geometric
pandas
numpy
matplotlib
seaborn
scikit-learn
shap
astropy
networkx
requests
tqdm
```

Install:

```bash
pip install torch torch-geometric pandas numpy matplotlib seaborn scikit-learn shap astropy networkx requests tqdm
```

---

## Usage

1. **Download dataset** — run cell 2 in the notebook (auto-cached to `exoplanet_archive.csv`)
2. **Run full pipeline** — execute all cells top-to-bottom in `SysGNN_Notebook.ipynb`
3. **Use saved model** — `sysgnn_best.pt` contains the best checkpoint by validation accuracy

```python
model = SysGNN(node_feat_dim=6, sys_feat_dim=3)
model.load_state_dict(torch.load('sysgnn_best.pt', map_location='cpu'))
model.eval()
```

---

## Citation

```
Rahman, A. (2026). SysGNN: A Graph Neural Network Framework for
Multi-Planet System Architecture Modeling. Indiana Wesleyan University.

Dataset: NASA Exoplanet Archive (https://exoplanetarchive.ipac.caltech.edu)
```

---

## File Structure

```
.
├── README.md
├── SysGNN_Notebook.ipynb       # Main notebook (data → training → figures)
├── SysGNN WithFigures.docx     # Paper manuscript
├── exoplanet_archive.csv       # Cached dataset (6,287 planets)
├── sysgnn_best.pt              # Best model checkpoint
├── fig1_architecture_distribution.png
├── fig2_period_mass_scatter.png
├── fig3_system_properties.png
├── fig4_system_graphs.png
├── fig5_training_curves.png
├── fig6_confusion_matrix.png
├── fig7_model_comparison.png
├── fig8_roc_curves.png
├── fig9_shap_attribution.png
├── fig10_missing_planet.png
└── fig11_jwst_ranking.png
```
