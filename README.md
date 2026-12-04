# PriTiGAN

This repository contains the implementation of the paper "PriTiGAN: A Privacy-Preserving Framework for Synthetic Time-Series Data Generation."

## About

Generative models can produce realistic synthetic time-series data for applications including energy consumption, financial markets, and network telemetry. However, training such models on real-world sensitive data introduces privacy risks, particularly through membership inference attacks that may reveal whether specific individuals or records were included in the training set. Conventional approaches typically apply differential privacy uniformly throughout the model, which can substantially impair the temporal dependencies and distributional characteristics that synthetic time-series models are intended to preserve.

This project proposes a dual-noise injection strategy that selectively applies differential privacy (DP-SGD) to the embedding and discriminator networks, the components through which training data enter adversarial training. We evaluate the proposed approach against TimeGAN, DoppelGANger, and DP-TimeGAN across three real-world datasets covering energy consumption, stock-market data, and MBA telecom records. We assess privacy using black-box and white-box membership inference attacks, and we evaluate utility using Jensen–Shannon divergence (JSD), Wasserstein distance, dynamic time warping (DTW), Pearson correlation coefficient (PCC), and downstream classification and regression performance across a range of privacy budgets, ε.

## What's in here

```
PriTi/
  model.py                    model + DP training logic + RDP accounting
  data.py                     dataset download/preprocessing
Evaluation/
  metrics.py                  JSD, WD, DTW, PCC, downstream classification/regression, memorization diagnostic
MIA/
  attacks.py                  black-box and white-box membership inference attacks
Configs/
  default.yaml
train.py
evaluate.py
privacy_sweep.py              noise_multiplier -> epsilon lookup, without a full training run
recompute_component_eps.py    epsilon under the batch-level clipping sensitivity 2C (see Privacy accounting)
```

## Setup

```bash
git clone https://github.com/PadariyaDebo/PriTiGAN.git
cd PriTiGAN
pip install -r requirements.txt
```

`tensorflow-privacy==0.9.0` only installs on Python 3.9–3.11. TensorFlow 2.15 uses the GPU on Linux, or on Windows through WSL2.

## Datasets

We use the following datasets for our implementation:

- **Stock** — Google (GOOG) daily historical prices (2004–2019), originally from [Yahoo Finance](https://finance.yahoo.com/quote/GOOG/history?p=GOOG), preprocessed and distributed by the original TimeGAN authors: [jsyoon0823/TimeGAN/data/stock_data.csv](https://github.com/jsyoon0823/TimeGAN/blob/master/data/stock_data.csv).

- **Energy** — [UCI Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) (id 374), recorded every 10 minutes, preprocessed and distributed by the original TimeGAN authors: [jsyoon0823/TimeGAN/data/energy_data.csv](https://github.com/jsyoon0823/TimeGAN/blob/master/data/energy_data.csv).

- **MBA** — Measuring Broadband America, collected by the [FCC](https://www.fcc.gov/general/measuring-broadband-america), preprocessed to the same reduced form used by the original DoppelGANger authors ([fjxmlzn/DoppelGANger](https://github.com/fjxmlzn/DoppelGANger/blob/master/data/README.md)): 600 homes, 6-hour averages over 1–15 October 2017. We model the two numeric features (traffic bytes, ping loss rate); the static attributes (ISP, technology, state) are not modelled.

| | Energy | Stock | MBA |
|---|---|---|---|
| Time steps | 19,735 | 3,685 | 33,600 (600 homes × 56) |
| Features modelled | 28 | 6 | 2 |
| Sequence length T | 24 | 24 | 56 |
| Training / test windows | 13,791 / 5,898 | 2,556 / 1,083 | 23,465 / 10,025 |
| Batch size | 128 | 128 | 100 |

Preprocessing (`PriTi/data.py`), in this order: (1) chronological split, first 70% of time steps for training and last 30% for testing; (2) min–max scaling fitted on the training partition only; (3) windows of length T with stride 1, built separately inside each partition, so no window spans both; (4) training windows are shuffled, test windows keep their order.

## Training

```bash
python train.py --dataset stock
```

Autoencoder pretraining and supervisor pretraining (10,000 steps each, without noise, following TimeGAN), followed by 10,000 iterations of joint training in which the embedding/recovery and discriminator updates use DP-SGD, targeting eps ~= 1. Override noise/clipping directly:

```bash
python train.py --dataset stock --noise_mult 1.5 --l2_clip 1.0
```

`--baseline` for ablated variants:

```bash
python train.py --dataset stock --baseline dptimegan       # discriminator-only DP (the Dp-TimeGAN baseline)
python train.py --dataset stock --baseline embedding_only  # embedding-only DP
python train.py --dataset stock --baseline nondp           # no DP
```

Each run saves loss curves, model weights, generated samples, and `privacy_accounting.json` (sampling rate, noise multiplier, clip norm, per-network update counts, epsilon) to `outputs/<dataset>/`.

## Evaluation

```bash
python evaluate.py --dataset stock
```

Fidelity metrics (JSD/WD/DTW/PCC), memorization check, both MIA attacks, PCA/t-SNE plots; results are also saved to `evaluation_results.json`. Classification and regression are run 5 times with different seeds and reported as mean ± std. In the paper, each configuration was additionally trained 3 times with different seeds.

## Memorization check

For each synthetic sequence, find its nearest real neighbor in the training set and in the test set. A memorizing generator will sit closer to training records than test records; a generalizing one should sit roughly equidistant from both. The "too close" threshold is calibrated against how close held-out test sequences naturally get to training sequences, rather than a fixed value.

Runs automatically as part of `evaluate.py`; shows up in the summary as a train/test distance ratio and a "% suspiciously close" figure.

## Privacy accounting

- **Privacy unit:** one training window (T consecutive time steps), add/remove adjacency, δ = 10⁻⁵. Because windows overlap, a single time step appears in up to T windows; time-step-level or entity-level protection would require group-privacy accounting.
- **Clipping and sensitivity:** the DP optimizer is used with `num_microbatches=1`, so the gradient of the batch-averaged loss is clipped to norm C and Gaussian noise N(0, σ²C²I) is added. Adding or removing one window can change the clipped gradient by up to 2C, so the effective noise multiplier is σ/2.
- **Accounting:** the embedding and discriminator updates are each modeled as a Poisson-subsampled Gaussian mechanism and composed via Rényi Differential Privacy (RDP) with Google's [`dp_accounting`](https://github.com/google/differential-privacy/tree/main/python/dp_accounting), then converted to (ε, δ). Batches are formed by shuffling, while the accountant assumes Poisson subsampling.
- **Scope:** the (ε, δ) bound covers the DPSGD updates of the embedding and discriminator networks. The pretraining phases and the generator's supervised and variance losses access the training data without noise, so the bound does not extend end to end to the released synthetic data, whose privacy is assessed empirically with the membership inference attacks below. The min–max scaling parameters are computed from the training data and are not covered by the accounting.

`train.py` and `privacy_sweep.py` report ε computed with sensitivity C (the nominal budgets used in the paper's tables). To compute ε under the batch-level sensitivity 2C:

```bash
python recompute_component_eps.py outputs/
```

To check what epsilon a noise multiplier gets before a full run:

```bash
python privacy_sweep.py --dataset stock --noise_mults 1.0 5.0 20.0 90.0
```

## MIA

- **Black-box (Monte Carlo)**, Hilprecht et al. — attacker queries the generator only. PCA to 5 components, then nearest-neighbor distance.
- **White-box (discriminator-based)**, Hayes et al. (LOGAN) — attacker has the discriminator and uses its confidence scores.

Each attack is run 5 times with different random samples of 500 member (training) and 500 non-member (test) windows. Both are reported as AUC; 0.5 = random guessing. Attack results are empirical evidence of resistance to these attacks; they do not by themselves establish differential privacy.

## Reproducibility

Seeded throughout (`seed=42` default, NumPy and TF); repeated training runs use different seeds. Original experiments ran on an Intel Xeon W-2255 with an RTX A5000 (24GB), CUDA 12.0.

## Citation

```
Padariya, D.; Taherkhani, A.; Boiten, E.; Wagner, I. "PriTiGAN: A Privacy-Preserving Framework for Synthetic Time-Series Data Generation."
```

See also `CITATION.cff`.

## License

MIT — see `LICENSE`.

