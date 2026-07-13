# Predictive Maintenance: Bearing Fault Detection & Tool Wear Prediction

Two industrial datasets. Six notebooks. The same question throughout: can a model trained on one machine generalize to a different machine it has never seen?

Both series use leave-one-out validation — training on one piece of hardware, testing on another with a different failure mode. That's the constraint that makes the results meaningful.

---

## Datasets

**NASA IMS Bearing Dataset**
- 2,156 files of raw vibration data from 4 bearings (20 kHz, 8 channels)
- Run-to-failure experiment: Oct 22 – Nov 25, 2003
- Bearing 3 developed an inner race defect; Bearing 4 a roller element defect
- Bearings 1 and 2 stayed healthy throughout

**PHM 2010 Data Challenge (CNC Tool Wear)**
- 3 cutters (C1, C4, C6) across ~315 cuts each
- 7 sensor channels: force (X/Y/Z), vibration (X/Y/Z), acoustic emission RMS
- Sampling rate: 50 kHz; flank wear ground truth measured per cut
- Failure threshold: ~165 µm flank wear

---

## Notebooks

### NASA IMS Bearing

| Notebook | Kaggle | What it does | Validation |
|---|---|---|---|
| `nasa-ims/01_eda.ipynb` | [link](https://www.kaggle.com/code/devkarankh/nasa-ims-bearing-eda) | RMS aggregation from raw ASCII files; degradation trajectory per bearing; RUL labeling at 500-hour threshold | — |
| `nasa-ims/02_traditional_ml.ipynb` | [link](https://www.kaggle.com/code/devkarankh/nasa-ims-bearing-traditional-ml) | 10 vibration features (RMS, Kurtosis, Skewness, Crest Factor); 5 models compared | Train on Bearing 3 (inner race), test on Bearing 4 (roller element) |
| `nasa-ims/03_deep_learning_cnn_lstm.ipynb` | [link](https://www.kaggle.com/code/devkarankh/nasa-ims-bearing-dl) | Raw signal input; MLP, 1D CNN, and CNN-LSTM compared in PyTorch | Train on Set 2, test on Set 3 (different experiment) |

**Traditional ML results on Bearing 4 (unseen failure mode):**

| Model | RMSE | R² |
|---|---|---|
| Ridge Regression | 74.43 | 0.48 |
| SVR | 47.21 | 0.79 |
| KNN | 49.61 | 0.77 |
| Random Forest | 45.71 | 0.80 |
| XGBoost | 45.64 | **0.80** |

**Deep learning training (CNN-LSTM, 50 epochs):**

| Epoch | Train RMSE | Val RMSE |
|---|---|---|
| 1 | 439.79 | 741.06 |
| 50 | 102.71 | 477.33 |

---

### PHM 2010 Tool Wear

| Notebook | Kaggle | What it does | Validation |
|---|---|---|---|
| `phm2010/01_eda.ipynb` | [link](https://www.kaggle.com/code/devkarankh/phm2010-eda) | Raw signal visualization; FFT (blade pass frequency ~520 Hz and harmonics); CWT wavelet scalograms showing how frequency content shifts as the tool wears | — |
| `phm2010/02_feature_engineering_ml.ipynb` | [link](https://www.kaggle.com/code/devkarankh/phm2010-feature-engineering-and-ml) | 73 features per cut: time-domain stats + Daubechies-4 wavelet energy at 4 decomposition levels; 4 models compared | Train on C1 + C4, test on C6 (unseen tool) |
| `phm2010/03_deep_learning_tcn_xai.ipynb` | [link](https://www.kaggle.com/code/devkarankh/phm2010-dl) | Three architectures: CNN-LSTM, TCN (dilated convolutions), 2D wavelet-CNN; gradient saliency maps show which frequency bands the model uses | Train on C1 + C4, test on C6 |

**Feature engineering + ML results on unseen tool C6:**

| Model | RMSE | R² |
|---|---|---|
| Ridge Regression | 228.37 | -22.90 |
| SVR | 46.04 | 0.03 |
| Random Forest | 27.29 | **0.66** |
| XGBoost | 30.91 | 0.56 |

Top feature by importance: `force_x_wave_energy_L1` (Level 1 wavelet energy of X-axis force).

**Deep learning results on unseen tool C6 (15 epochs):**

| Model | Val RMSE |
|---|---|
| CNN-LSTM | 128.88 |
| 2D Wavelet-CNN | 62.93 |
| TCN | **54.81** |

The TCN converged by epoch 4 (RMSE 49.7). The saliency maps on the TCN point to specific frequency bands in the force signal — not the vibration channels — as the primary wear indicators.

---

## Setup

```bash
pip install numpy pandas scikit-learn xgboost torch torchvision scipy pywavelets matplotlib
```

Datasets:
- [NASA IMS Bearing Dataset](https://www.kaggle.com/datasets/vinayak123tyagi/bearing-dataset)
- [PHM 2010 Data Challenge](https://www.kaggle.com/datasets/rabahba/phm-data-challenge-2010)

Place data in the paths referenced in each notebook's data loading cells.

---

## Author

Built by **[Karan Khatavkar](https://karankh.tech)** — AI/ML engineer (LLM, RAG & NLP), open to freelance & contract work.
